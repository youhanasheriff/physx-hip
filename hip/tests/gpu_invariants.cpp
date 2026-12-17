// Copyright (c) 2026 Youhana Sheriff
// SPDX-License-Identifier: Apache-2.0
//
// Invariant-based validation suite for PhysX GPU-only features under HIP:
//   1. GPU SDF collision (3D textures, tex3D<float>, buildGPUData = true)
//   2. PBD fluid particles (containment, finiteness, gravity settling)
//   3. Deformable volume / FEM soft body (signed tet volume, zero inversions, floor rest)
//   4. Deformable surface / FEM cloth (pinned vertex invariance, sag, bounded edge stretch)
//   5. Direct GPU API (rigid body & articulation GPU read/write/reset round-trips)
//   6. ConvexCore GPU collision (device function pointers in convexCoreCollision.cu)
//
// This file is part of the HIP port and is not part of upstream PhysX.
//
// usage: gpu_invariants [--verbose]
// exit code 0 when every invariant test passes.

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "extensions/PxParticleExt.h"
#include "extensions/PxRemeshingExt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;

namespace
{

PxDefaultAllocator gAllocator;

class CountingErrorCallback : public PxErrorCallback
{
public:
	int errors = 0;
	int warnings = 0;
	bool verbose = false;
	void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
	{
		const bool isError = (code & (PxErrorCode::eINTERNAL_ERROR | PxErrorCode::eABORT | PxErrorCode::eOUT_OF_MEMORY | PxErrorCode::eINVALID_OPERATION | PxErrorCode::eINVALID_PARAMETER)) != 0;
		if (isError) ++errors; else ++warnings;
		if (verbose || isError || errors + warnings <= 8)
			std::printf("    [physx %s] %s (%s:%d)\n", isError ? "error" : "warning", message, file, line);
	}
};

CountingErrorCallback gErrorCallback;
PxFoundation* gFoundation = nullptr;
PxPhysics* gPhysics = nullptr;
PxCudaContextManager* gCudaContextManager = nullptr;
PxMaterial* gMaterial = nullptr;

PxScene* createGpuScene(PxDefaultCpuDispatcher*& dispatcher, bool directGpuApi = false)
{
	PxSceneDesc desc(gPhysics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	dispatcher = PxDefaultCpuDispatcherCreate(4);
	desc.cpuDispatcher = dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.cudaContextManager = gCudaContextManager;
	desc.flags |= PxSceneFlag::eENABLE_PCM | PxSceneFlag::eENABLE_GPU_DYNAMICS;
	if (directGpuApi)
		desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API | PxSceneFlag::eDISABLE_SLEEPING;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.solverType = PxSolverType::eTGS;
	return gPhysics->createScene(desc);
}

// Build a closed outward-winding box triangle mesh centered at `center` with half extents `h`.
void makeBoxMesh(PxArray<PxVec3>& verts, PxArray<PxU32>& indices, const PxVec3& center, const PxVec3& h)
{
	verts.clear();
	indices.clear();
	const PxVec3 v[8] = {
		center + PxVec3(-h.x, -h.y, -h.z),
		center + PxVec3( h.x, -h.y, -h.z),
		center + PxVec3( h.x,  h.y, -h.z),
		center + PxVec3(-h.x,  h.y, -h.z),
		center + PxVec3(-h.x, -h.y,  h.z),
		center + PxVec3( h.x, -h.y,  h.z),
		center + PxVec3( h.x,  h.y,  h.z),
		center + PxVec3(-h.x,  h.y,  h.z),
	};
	for (int i = 0; i < 8; ++i)
		verts.pushBack(v[i]);

	// Outward CCW faces
	const PxU32 tris[36] = {
		0, 2, 1,  0, 3, 2, // -Z
		4, 5, 6,  4, 6, 7, // +Z
		0, 1, 5,  0, 5, 4, // -Y
		3, 7, 6,  3, 6, 2, // +Y
		0, 4, 7,  0, 7, 3, // -X
		1, 2, 6,  1, 6, 5, // +X
	};
	for (int i = 0; i < 36; ++i)
		indices.pushBack(tris[i]);
}

PxTriangleMesh* cookSdfBoxMesh(const PxVec3& halfExtents, PxReal spacing)
{
	PxArray<PxVec3> verts;
	PxArray<PxU32> indices;
	makeBoxMesh(verts, indices, PxVec3(0.0f), halfExtents);

	PxCookingParams params(gPhysics->getTolerancesScale());
	params.meshWeldTolerance = 1e-5f;
	params.meshPreprocessParams = PxMeshPreprocessingFlags(PxMeshPreprocessingFlag::eWELD_VERTICES | PxMeshPreprocessingFlag::eENABLE_INERTIA);
	params.buildTriangleAdjacencies = false;
	params.buildGPUData = true;

	PxSDFDesc sdfDesc;
	sdfDesc.spacing = spacing;
	sdfDesc.subgridSize = 6;
	sdfDesc.bitsPerSubgridPixel = PxSdfBitsPerSubgridPixel::e16_BIT_PER_PIXEL;
	sdfDesc.numThreadsForSdfConstruction = 4;

	PxTriangleMeshDesc meshDesc;
	meshDesc.points.count = verts.size();
	meshDesc.points.stride = sizeof(PxVec3);
	meshDesc.points.data = verts.begin();
	meshDesc.triangles.count = indices.size() / 3;
	meshDesc.triangles.stride = 3 * sizeof(PxU32);
	meshDesc.triangles.data = indices.begin();
	meshDesc.sdfDesc = &sdfDesc;

	return PxCreateTriangleMesh(params, meshDesc, gPhysics->getPhysicsInsertionCallback());
}

// ---------------------------------------------------------------------------
// 1. GPU SDF collision test (exercises 3D textures / tex3D<float> on GPU)
// ---------------------------------------------------------------------------
bool testSdfGpuCollision()
{
	std::printf("sdf-gpu-collision\n");
	gErrorCallback.errors = gErrorCallback.warnings = 0;

	PxDefaultCpuDispatcher* dispatcher = nullptr;
	PxScene* scene = createGpuScene(dispatcher);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null\n");
		return false;
	}

	// Static platform at y in [0, 2] backed by a GPU SDF 3D texture.
	PxTriangleMesh* staticSdfMesh = cookSdfBoxMesh(PxVec3(3.0f, 1.0f, 3.0f), 0.25f);
	// Dynamic cube (half-extent 0.5) also backed by a GPU SDF 3D texture (SDF-vs-SDF).
	PxTriangleMesh* dynSdfMesh = cookSdfBoxMesh(PxVec3(0.5f, 0.5f, 0.5f), 0.1f);
	if (!staticSdfMesh || !dynSdfMesh)
	{
		std::printf("    FAIL cooking SDF triangle meshes failed\n");
		scene->release();
		dispatcher->release();
		return false;
	}

	PxRigidStatic* platform = gPhysics->createRigidStatic(PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*platform, PxTriangleMeshGeometry(staticSdfMesh), *gMaterial);
	scene->addActor(*platform);

	// 4 spheres dropped onto the y=2.0 SDF platform (expected resting centre y ~ 2.4).
	const PxReal sphereR = 0.4f;
	std::vector<PxRigidDynamic*> spheres;
	const PxVec3 spherePos[4] = {
		PxVec3(-1.5f, 4.0f, -1.5f),
		PxVec3( 1.5f, 4.2f, -1.5f),
		PxVec3(-1.5f, 4.4f,  1.5f),
		PxVec3( 1.5f, 4.6f,  1.5f),
	};
	for (int i = 0; i < 4; ++i)
	{
		PxRigidDynamic* s = PxCreateDynamic(*gPhysics, PxTransform(spherePos[i]), PxSphereGeometry(sphereR), *gMaterial, 10.0f);
		s->setSolverIterationCounts(16, 1);
		scene->addActor(*s);
		spheres.push_back(s);
	}

	// Dynamic SDF mesh cube dropped onto the center of the static SDF platform (expected centre y ~ 2.5).
	PxRigidDynamic* sdfBox = gPhysics->createRigidDynamic(PxTransform(PxVec3(0.0f, 4.5f, 0.0f)));
	PxShape* sdfShape = PxRigidActorExt::createExclusiveShape(*sdfBox, PxTriangleMeshGeometry(dynSdfMesh), *gMaterial);
	sdfShape->setContactOffset(0.04f);
	sdfShape->setRestOffset(0.0f);
	PxRigidBodyExt::updateMassAndInertia(*sdfBox, 10.0f);
	sdfBox->setSolverIterationCounts(32, 1);
	scene->addActor(*sdfBox);

	bool ok = true;
	for (int step = 0; step < 180; ++step)
	{
		if (!scene->simulate(1.0f / 60.0f) || !scene->fetchResults(true))
		{
			std::printf("    FAIL simulate/fetchResults failed at step %d\n", step);
			ok = false;
			break;
		}
	}

	PxReal minSphereY = PX_MAX_F32, maxSphereY = -PX_MAX_F32, maxSphereSpeed = 0.0f;
	for (PxRigidDynamic* s : spheres)
	{
		const PxTransform p = s->getGlobalPose();
		const PxVec3 v = s->getLinearVelocity();
		if (!p.p.isFinite() || !p.q.isFinite() || !v.isFinite() || PxAbs(p.q.magnitude() - 1.0f) > 1e-3f)
			ok = false;
		minSphereY = PxMin(minSphereY, p.p.y);
		maxSphereY = PxMax(maxSphereY, p.p.y);
		maxSphereSpeed = PxMax(maxSphereSpeed, v.magnitude());
	}

	const PxTransform boxPose = sdfBox->getGlobalPose();
	const PxVec3 boxVel = sdfBox->getLinearVelocity();
	const bool boxFinite = boxPose.p.isFinite() && boxPose.q.isFinite() && boxVel.isFinite() && PxAbs(boxPose.q.magnitude() - 1.0f) <= 1e-3f;

	std::printf("    spheres y=[%.3f, %.3f] (expect ~2.40) maxSpeed=%.3f, sdfBox y=%.3f (expect ~2.50) speed=%.3f, reports=%d\n",
		double(minSphereY), double(maxSphereY), double(maxSphereSpeed), double(boxPose.p.y), double(boxVel.magnitude()),
		gErrorCallback.errors + gErrorCallback.warnings);

	if (gErrorCallback.errors + gErrorCallback.warnings != 0)
	{
		std::printf("    FAIL PhysX reported %d error(s), %d warning(s)\n", gErrorCallback.errors, gErrorCallback.warnings);
		ok = false;
	}
	if (minSphereY < 2.30f || maxSphereY > 2.55f || maxSphereSpeed > 0.25f)
	{
		std::printf("    FAIL spheres did not rest cleanly on SDF surface\n");
		ok = false;
	}
	if (!boxFinite || boxPose.p.y < 2.35f || boxPose.p.y > 2.70f || boxVel.magnitude() > 0.25f)
	{
		std::printf("    FAIL dynamic SDF box did not rest cleanly on static SDF platform\n");
		ok = false;
	}

	scene->release();
	dispatcher->release();
	staticSdfMesh->release();
	dynSdfMesh->release();
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

// ---------------------------------------------------------------------------
// 2. PBD Fluid Particles invariant test
// ---------------------------------------------------------------------------
bool testPbdParticles()
{
	std::printf("pbd-particles\n");
	gErrorCallback.errors = gErrorCallback.warnings = 0;

	PxDefaultCpuDispatcher* dispatcher = nullptr;
	PxScene* scene = createGpuScene(dispatcher);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null\n");
		return false;
	}

	// Open-top box container: floor at y=0, walls at x=+-2, z=+-2.
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial));
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane( 1, 0, 0, 2.0f), *gMaterial));
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(-1, 0, 0, 2.0f), *gMaterial));
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 0,  1, 2.0f), *gMaterial));
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 0, -1, 2.0f), *gMaterial));

	const PxU32 nx = 8, ny = 8, nz = 8;
	const PxU32 numParticles = nx * ny * nz;
	const PxReal spacing = 0.2f;
	const PxReal restOffset = 0.5f * spacing / 0.6f;
	const PxReal fluidRestOffset = restOffset * 0.6f;
	const PxReal particleMass = 1000.0f * 1.333f * 3.14159f * spacing * spacing * spacing;

	PxPBDMaterial* mat = gPhysics->createPBDMaterial(0.05f, 0.05f, 0.0f, 0.002f, 0.5f, 0.005f, 0.01f, 0.0f, 0.0f);
	PxPBDParticleSystem* ps = gPhysics->createPBDParticleSystem(*gCudaContextManager, 96);
	ps->setRestOffset(restOffset);
	ps->setContactOffset(restOffset + 0.01f);
	ps->setParticleContactOffset(fluidRestOffset / 0.6f);
	ps->setSolidRestOffset(restOffset);
	ps->setFluidRestOffset(fluidRestOffset);
	ps->setMaxLinearVelocity(restOffset * 100.0f);
	scene->addActor(*ps);

	const PxU32 phaseId = ps->createPhase(mat, PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid | PxParticlePhaseFlag::eParticlePhaseSelfCollide));
	PxU32* phases = PX_EXT_PINNED_MEMORY_ALLOC(PxU32, *gCudaContextManager, numParticles);
	PxVec4* posInvMass = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *gCudaContextManager, numParticles);
	PxVec4* vel = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *gCudaContextManager, numParticles);

	PxReal initComY = 0.0f;
	PxU32 idx = 0;
	for (PxU32 i = 0; i < nx; ++i)
	{
		for (PxU32 j = 0; j < ny; ++j)
		{
			for (PxU32 k = 0; k < nz; ++k)
			{
				const PxReal x = -0.7f + PxReal(i) * spacing;
				const PxReal y =  1.5f + PxReal(j) * spacing;
				const PxReal z = -0.7f + PxReal(k) * spacing;
				posInvMass[idx] = PxVec4(x, y, z, 1.0f / particleMass);
				vel[idx] = PxVec4(0.0f);
				phases[idx] = phaseId;
				initComY += y;
				++idx;
			}
		}
	}
	initComY /= PxReal(numParticles);

	ExtGpu::PxParticleBufferDesc bufDesc;
	bufDesc.maxParticles = numParticles;
	bufDesc.numActiveParticles = numParticles;
	bufDesc.positions = posInvMass;
	bufDesc.velocities = vel;
	bufDesc.phases = phases;
	PxParticleBuffer* pbuf = ExtGpu::PxCreateAndPopulateParticleBuffer(bufDesc, gCudaContextManager);
	ps->addParticleBuffer(pbuf);

	bool ok = true;
	for (int step = 0; step < 120; ++step)
	{
		if (!scene->simulate(1.0f / 60.0f) || !scene->fetchResults(true))
		{
			std::printf("    FAIL simulate/fetchResults failed at step %d\n", step);
			ok = false;
			break;
		}
	}

	{
		PxScopedCudaLock lock(*gCudaContextManager);
		PxCudaContext* ctx = gCudaContextManager->getCudaContext();
		ctx->memcpyDtoH(posInvMass, reinterpret_cast<CUdeviceptr>(pbuf->getPositionInvMasses()), numParticles * sizeof(PxVec4));
		ctx->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(pbuf->getVelocities()), numParticles * sizeof(PxVec4));
	}

	PxU32 nonFinite = 0, escaped = 0, badMass = 0;
	PxReal minY = PX_MAX_F32, maxY = -PX_MAX_F32, finalComY = 0.0f;
	for (PxU32 i = 0; i < numParticles; ++i)
	{
		const PxVec4& p = posInvMass[i];
		const PxVec4& v = vel[i];
		if (!p.isFinite() || !v.isFinite())
		{
			++nonFinite;
			continue;
		}
		if (p.w <= 0.0f)
			++badMass;
		if (PxAbs(p.x) > 2.2f || PxAbs(p.z) > 2.2f || p.y < -0.15f || p.y > 6.0f)
			++escaped;
		minY = PxMin(minY, p.y);
		maxY = PxMax(maxY, p.y);
		finalComY += p.y;
	}
	finalComY /= PxReal(numParticles);

	std::printf("    %u particles: initCoM.y=%.3f -> finalCoM.y=%.3f, y=[%.3f, %.3f], nonFinite=%u, escaped=%u, reports=%d\n",
		numParticles, double(initComY), double(finalComY), double(minY), double(maxY),
		nonFinite, escaped, gErrorCallback.errors + gErrorCallback.warnings);

	if (gErrorCallback.errors + gErrorCallback.warnings != 0)
	{
		std::printf("    FAIL PhysX reported %d error(s), %d warning(s)\n", gErrorCallback.errors, gErrorCallback.warnings);
		ok = false;
	}
	if (nonFinite != 0 || badMass != 0 || escaped != 0)
	{
		std::printf("    FAIL particle invariants violated (nonFinite=%u badMass=%u escaped=%u)\n", nonFinite, badMass, escaped);
		ok = false;
	}
	if (!(finalComY < initComY - 0.5f && finalComY > 0.1f))
	{
		std::printf("    FAIL particles did not fall and settle above floor\n");
		ok = false;
	}

	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, phases);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, posInvMass);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, vel);
	ps->removeParticleBuffer(pbuf);
	pbuf->release();
	scene->release();
	dispatcher->release();
	mat->release();
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

// ---------------------------------------------------------------------------
// 3. Deformable Volume (FEM Soft Body) invariant test
// ---------------------------------------------------------------------------
PxReal tetSignedVolume(const PxVec3& a, const PxVec3& b, const PxVec3& c, const PxVec3& d)
{
	return (b - a).cross(c - a).dot(d - a) / 6.0f;
}

bool testDeformableVolume()
{
	std::printf("deformable-volume\n");
	gErrorCallback.errors = gErrorCallback.warnings = 0;

	PxDefaultCpuDispatcher* dispatcher = nullptr;
	PxScene* scene = createGpuScene(dispatcher);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null\n");
		return false;
	}
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial));

	PxArray<PxVec3> triVerts;
	PxArray<PxU32> triIndices;
	makeBoxMesh(triVerts, triIndices, PxVec3(0.0f, 3.0f, 0.0f), PxVec3(1.0f, 1.0f, 1.0f));
	PxRemeshingExt::limitMaxEdgeLength(triIndices, triVerts, 0.7f);

	PxCookingParams params(gPhysics->getTolerancesScale());
	params.meshWeldTolerance = 0.001f;
	params.meshPreprocessParams = PxMeshPreprocessingFlags(PxMeshPreprocessingFlag::eWELD_VERTICES);
	params.buildTriangleAdjacencies = false;
	params.buildGPUData = true;

	PxSimpleTriangleMesh surfaceMesh;
	surfaceMesh.points.count = triVerts.size();
	surfaceMesh.points.data = triVerts.begin();
	surfaceMesh.triangles.count = triIndices.size() / 3;
	surfaceMesh.triangles.data = triIndices.begin();

	PxDeformableVolumeMesh* volMesh = PxDeformableVolumeExt::createDeformableVolumeMesh(params, surfaceMesh, 6, gPhysics->getPhysicsInsertionCallback());
	PxDeformableVolume* vol = gPhysics->createDeformableVolume(*gCudaContextManager);
	if (!volMesh || !vol)
	{
		std::printf("    FAIL failed to create deformable volume\n");
		scene->release();
		dispatcher->release();
		return false;
	}

	PxDeformableVolumeMaterial* mat = gPhysics->createDeformableVolumeMaterial(2.0e5f, 0.35f, 0.1f, 0.02f);
	PxShape* shape = gPhysics->createShape(PxTetrahedronMeshGeometry(volMesh->getCollisionMesh()), &mat, 1, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	vol->attachShape(*shape);
	vol->attachSimulationMesh(*volMesh->getSimulationMesh(), *volMesh->getDeformableVolumeAuxData());
	scene->addActor(*vol);

	PxVec4* simPosPinned = nullptr;
	PxVec4* simVelPinned = nullptr;
	PxVec4* collPosPinned = nullptr;
	PxVec4* restPosPinned = nullptr;
	PxDeformableVolumeExt::allocateAndInitializeHostMirror(*vol, gCudaContextManager, simPosPinned, simVelPinned, collPosPinned, restPosPinned);
	PxDeformableVolumeExt::transform(*vol, PxTransform(PxIdentity), 1.0f, simPosPinned, simVelPinned, collPosPinned, restPosPinned);
	PxDeformableVolumeExt::updateMass(*vol, 100.0f, 50.0f, simPosPinned);
	PxDeformableVolumeExt::copyToDevice(*vol, PxDeformableVolumeDataFlag::eALL, simPosPinned, simVelPinned, collPosPinned, restPosPinned);
	vol->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
	vol->setSolverIterationCounts(30);

	const PxTetrahedronMesh* simMesh = vol->getSimulationMesh();
	const PxU32 nbVerts = simMesh->getNbVertices();
	const PxU32 nbTets = simMesh->getNbTetrahedrons();
	const bool is16Bit = bool(simMesh->getTetrahedronMeshFlags() & PxTetrahedronMeshFlag::e16_BIT_INDICES);
	const void* tetRaw = simMesh->getTetrahedrons();

	auto getTetIdx = [&](PxU32 t, PxU32 k) -> PxU32 {
		if (is16Bit)
			return static_cast<const PxU16*>(tetRaw)[4 * t + k];
		return static_cast<const PxU32*>(tetRaw)[4 * t + k];
	};

	std::vector<PxReal> restTetVols(nbTets);
	PxReal restTotalVol = 0.0f;
	PxReal initComY = 0.0f;
	for (PxU32 v = 0; v < nbVerts; ++v)
		initComY += simPosPinned[v].y;
	initComY /= PxReal(nbVerts);

	for (PxU32 t = 0; t < nbTets; ++t)
	{
		const PxVec3 p0 = simPosPinned[getTetIdx(t, 0)].getXYZ();
		const PxVec3 p1 = simPosPinned[getTetIdx(t, 1)].getXYZ();
		const PxVec3 p2 = simPosPinned[getTetIdx(t, 2)].getXYZ();
		const PxVec3 p3 = simPosPinned[getTetIdx(t, 3)].getXYZ();
		restTetVols[t] = tetSignedVolume(p0, p1, p2, p3);
		restTotalVol += PxAbs(restTetVols[t]);
	}

	bool ok = true;
	for (int step = 0; step < 120; ++step)
	{
		if (!scene->simulate(1.0f / 60.0f) || !scene->fetchResults(true))
		{
			std::printf("    FAIL simulate/fetchResults failed at step %d\n", step);
			ok = false;
			break;
		}
	}

	{
		PxScopedCudaLock lock(*gCudaContextManager);
		gCudaContextManager->getCudaContext()->memcpyDtoH(simPosPinned, reinterpret_cast<CUdeviceptr>(vol->getSimPositionInvMassBufferD()), nbVerts * sizeof(PxVec4));
	}

	PxU32 nonFinite = 0, invertedTets = 0;
	PxReal finalTotalVol = 0.0f, minY = PX_MAX_F32, finalComY = 0.0f;
	for (PxU32 v = 0; v < nbVerts; ++v)
	{
		if (!simPosPinned[v].isFinite())
		{
			++nonFinite;
			continue;
		}
		minY = PxMin(minY, simPosPinned[v].y);
		finalComY += simPosPinned[v].y;
	}
	finalComY /= PxReal(nbVerts);

	for (PxU32 t = 0; t < nbTets; ++t)
	{
		const PxVec3 p0 = simPosPinned[getTetIdx(t, 0)].getXYZ();
		const PxVec3 p1 = simPosPinned[getTetIdx(t, 1)].getXYZ();
		const PxVec3 p2 = simPosPinned[getTetIdx(t, 2)].getXYZ();
		const PxVec3 p3 = simPosPinned[getTetIdx(t, 3)].getXYZ();
		const PxReal volT = tetSignedVolume(p0, p1, p2, p3);
		if (restTetVols[t] * volT <= 0.0f)
			++invertedTets;
		finalTotalVol += PxAbs(volT);
	}
	const PxReal volRatio = restTotalVol > 0.0f ? (finalTotalVol / restTotalVol) : 0.0f;

	std::printf("    %u verts, %u tets: volRatio=%.3f, inverted=%u, initCoM.y=%.3f -> finalCoM.y=%.3f, minY=%.3f, nonFinite=%u, reports=%d\n",
		nbVerts, nbTets, double(volRatio), invertedTets, double(initComY), double(finalComY), double(minY), nonFinite,
		gErrorCallback.errors + gErrorCallback.warnings);

	if (gErrorCallback.errors + gErrorCallback.warnings != 0)
	{
		std::printf("    FAIL PhysX reported %d error(s), %d warning(s)\n", gErrorCallback.errors, gErrorCallback.warnings);
		ok = false;
	}
	if (nonFinite != 0 || invertedTets != 0 || volRatio < 0.70f || volRatio > 1.30f)
	{
		std::printf("    FAIL FEM volume invariants violated\n");
		ok = false;
	}
	if (minY < -0.15f || minY > 0.30f || !(finalComY < initComY - 1.0f))
	{
		std::printf("    FAIL soft body did not fall and rest on ground plane\n");
		ok = false;
	}

	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, simPosPinned);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, simVelPinned);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, collPosPinned);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, restPosPinned);
	scene->release();
	dispatcher->release();
	volMesh->release();
	mat->release();
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

// ---------------------------------------------------------------------------
// 4. Deformable Surface (FEM Cloth) invariant test
// ---------------------------------------------------------------------------
bool testDeformableSurface()
{
	std::printf("deformable-surface\n");
	gErrorCallback.errors = gErrorCallback.warnings = 0;

	PxDefaultCpuDispatcher* dispatcher = nullptr;
	PxScene* scene = createGpuScene(dispatcher);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null\n");
		return false;
	}
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial));

	const PxU32 numX = 11, numZ = 11;
	const PxReal sizeX = 4.0f, sizeZ = 4.0f;
	const PxReal dx = sizeX / PxReal(numX - 1);
	const PxReal dz = sizeZ / PxReal(numZ - 1);
	const PxReal thickness = 0.002f, density = 200.0f;

	PxArray<PxVec3> vertices;
	PxArray<PxVec3> velocity;
	PxArray<PxU32> triangles;
	PxArray<PxReal> triMasses;

	auto vid = [numZ](PxU32 i, PxU32 j) { return i * numZ + j; };
	for (PxU32 i = 0; i < numX; ++i)
	{
		for (PxU32 j = 0; j < numZ; ++j)
		{
			vertices.pushBack(PxVec3(PxReal(i) * dx - 0.5f * sizeX, 0.0f, PxReal(j) * dz - 0.5f * sizeZ));
			velocity.pushBack(PxVec3(0.0f));
		}
	}
	auto triAreaMass = [&](PxU32 a, PxU32 b, PxU32 c) {
		return 0.5f * (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a]).magnitude() * thickness * density;
	};
	for (PxU32 i = 1; i < numX; ++i)
	{
		for (PxU32 j = 1; j < numZ; ++j)
		{
			PxU32 a = vid(i - 1, j - 1), b = vid(i, j - 1), c = vid(i - 1, j), d = vid(i, j);
			triangles.pushBack(a); triangles.pushBack(b); triangles.pushBack(c);
			triMasses.pushBack(triAreaMass(a, b, c));
			triangles.pushBack(c); triangles.pushBack(b); triangles.pushBack(d);
			triMasses.pushBack(triAreaMass(c, b, d));
		}
	}

	PxCookingParams ckParams(gPhysics->getTolerancesScale());
	ckParams.meshWeldTolerance = 0.001f;
	ckParams.meshPreprocessParams = PxMeshPreprocessingFlags(PxMeshPreprocessingFlag::eWELD_VERTICES);
	ckParams.buildGPUData = true;

	PxTriangleMeshDesc meshDesc;
	meshDesc.points.count = vertices.size();
	meshDesc.points.stride = sizeof(PxVec3);
	meshDesc.points.data = vertices.begin();
	meshDesc.triangles.count = triangles.size() / 3;
	meshDesc.triangles.stride = 3 * sizeof(PxU32);
	meshDesc.triangles.data = triangles.begin();
	PxTriangleMesh* triMesh = PxCreateTriangleMesh(ckParams, meshDesc, gPhysics->getPhysicsInsertionCallback());

	PxDeformableSurfaceMaterial* mat = gPhysics->createDeformableSurfaceMaterial(1.0e5f, 0.3f, 0.2f, thickness, 0.0f, 1.0e3f);
	PxDeformableSurface* cloth = gPhysics->createDeformableSurface(*gCudaContextManager);
	PxShape* shape = gPhysics->createShape(PxTriangleMeshGeometry(triMesh), &mat, 1, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	cloth->attachShape(*shape);
	cloth->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
	cloth->setSolverIterationCounts(30);
	scene->addActor(*cloth);

	const PxTransform initXform(PxVec3(0.0f, 4.0f, 0.0f));
	PxVec4* posInvMassPinned = nullptr;
	PxVec4* velPinned = nullptr;
	PxVec4* restPosPinned = nullptr;
	PxDeformableSurfaceExt::allocateAndInitializeHostMirror(*cloth, vertices.begin(), velocity.begin(), vertices.begin(), 0.5f,
		initXform, gCudaContextManager, posInvMassPinned, velPinned, restPosPinned);
	PxDeformableSurfaceExt::distributeTriangleMassToVertices(*cloth, triMasses.begin(), posInvMassPinned);

	// Pin all 4 corners so the cloth sags like a trampoline / hammock.
	const PxU32 pinned[4] = {vid(0, 0), vid(numX - 1, 0), vid(0, numZ - 1), vid(numX - 1, numZ - 1)};
	PxVec3 pinnedInit[4];
	for (int p = 0; p < 4; ++p)
	{
		posInvMassPinned[pinned[p]].w = 0.0f;
		pinnedInit[p] = posInvMassPinned[pinned[p]].getXYZ();
	}

	shape->setContactOffset(2.0f * thickness);
	shape->setRestOffset(thickness);
	PxDeformableSurfaceExt::copyToDevice(*cloth, PxDeformableSurfaceDataFlag::eALL, vertices.size(), posInvMassPinned, velPinned, restPosPinned);

	bool ok = true;
	for (int step = 0; step < 120; ++step)
	{
		if (!scene->simulate(1.0f / 60.0f) || !scene->fetchResults(true))
		{
			std::printf("    FAIL simulate/fetchResults failed at step %d\n", step);
			ok = false;
			break;
		}
	}

	{
		PxScopedCudaLock lock(*gCudaContextManager);
		gCudaContextManager->getCudaContext()->memcpyDtoH(posInvMassPinned, reinterpret_cast<CUdeviceptr>(cloth->getPositionInvMassBufferD()), vertices.size() * sizeof(PxVec4));
	}

	PxU32 nonFinite = 0;
	PxReal minY = PX_MAX_F32, maxPinnedErr = 0.0f, maxStretch = 0.0f;
	for (PxU32 v = 0; v < vertices.size(); ++v)
	{
		if (!posInvMassPinned[v].isFinite())
		{
			++nonFinite;
			continue;
		}
		minY = PxMin(minY, posInvMassPinned[v].y);
	}
	for (int p = 0; p < 4; ++p)
		maxPinnedErr = PxMax(maxPinnedErr, (posInvMassPinned[pinned[p]].getXYZ() - pinnedInit[p]).magnitude());

	for (PxU32 i = 0; i < numX; ++i)
	{
		for (PxU32 j = 0; j < numZ; ++j)
		{
			const PxVec3 p = posInvMassPinned[vid(i, j)].getXYZ();
			if (i + 1 < numX)
				maxStretch = PxMax(maxStretch, (posInvMassPinned[vid(i + 1, j)].getXYZ() - p).magnitude() / dx);
			if (j + 1 < numZ)
				maxStretch = PxMax(maxStretch, (posInvMassPinned[vid(i, j + 1)].getXYZ() - p).magnitude() / dz);
		}
	}
	const PxReal centerY = posInvMassPinned[vid(numX / 2, numZ / 2)].y;
	const PxReal sag = 4.0f - centerY;

	std::printf("    %u verts: pinnedErr=%.6f m, centerSag=%.3f m, minY=%.3f m, maxStretch=%.3fx, nonFinite=%u, reports=%d\n",
		vertices.size(), double(maxPinnedErr), double(sag), double(minY), double(maxStretch), nonFinite,
		gErrorCallback.errors + gErrorCallback.warnings);

	if (gErrorCallback.errors + gErrorCallback.warnings != 0)
	{
		std::printf("    FAIL PhysX reported %d error(s), %d warning(s)\n", gErrorCallback.errors, gErrorCallback.warnings);
		ok = false;
	}
	if (nonFinite != 0 || maxPinnedErr > 1e-4f || sag < 0.10f || minY < 0.0f || maxStretch > 1.8f)
	{
		std::printf("    FAIL cloth invariants violated\n");
		ok = false;
	}

	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, posInvMassPinned);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, velPinned);
	PX_EXT_PINNED_MEMORY_FREE(*gCudaContextManager, restPosPinned);
	scene->release();
	dispatcher->release();
	triMesh->release();
	mat->release();
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

// ---------------------------------------------------------------------------
// 5. Direct GPU API round-trip test (rigid dynamics + articulation)
// ---------------------------------------------------------------------------
bool testDirectGpuApi()
{
	std::printf("direct-gpu-api\n");
	gErrorCallback.errors = gErrorCallback.warnings = 0;

	PxDefaultCpuDispatcher* dispatcher = nullptr;
	PxScene* scene = createGpuScene(dispatcher, true);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null\n");
		return false;
	}
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial));

	const PxU32 nbBodies = 8;
	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxRigidDynamicGPUIndex> rbIndices(nbBodies);
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		PxRigidDynamic* b = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(PxReal(i) * 3.0f, 5.0f, 0.0f)), PxSphereGeometry(0.5f), *gMaterial, 10.0f);
		scene->addActor(*b);
		bodies.push_back(b);
		rbIndices[i] = b->getGPUIndex();
	}

	// Fixed-base 2-DOF revolute articulation for Direct GPU API drive/readback.
	PxArticulationReducedCoordinate* art = gPhysics->createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(16, 1);
	PxArticulationLink* base = art->createLink(nullptr, PxTransform(PxVec3(-10.0f, 5.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.2f, 0.2f, 0.2f), *gMaterial);
	PxRigidBodyExt::updateMassAndInertia(*base, 10.0f);
	PxArticulationLink* link1 = art->createLink(base, PxTransform(PxVec3(-9.3f, 5.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*link1, PxBoxGeometry(0.5f, 0.1f, 0.1f), *gMaterial);
	PxRigidBodyExt::updateMassAndInertia(*link1, 5.0f);
	PxArticulationJointReducedCoordinate* j1 = link1->getInboundJoint();
	j1->setJointType(PxArticulationJointType::eREVOLUTE);
	j1->setParentPose(PxTransform(PxVec3(0.2f, 0.0f, 0.0f)));
	j1->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	j1->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
	j1->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-1.2f, 1.2f));
	j1->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(1000.0f, 50.0f, PxPerformanceEnvelope(500.0f)));
	j1->setDriveTarget(PxArticulationAxis::eSWING2, 0.0f);
	scene->addArticulation(*art);
	const PxArticulationGPUIndex artIndex = art->getGPUIndex();

	bool ok = true;
	// Step 30 frames to populate Direct GPU API state.
	for (int s = 0; s < 30; ++s)
		ok = ok && scene->simulate(1.0f / 60.0f) && scene->fetchResults(true);

	PxCudaContext* ctx = gCudaContextManager->getCudaContext();
	CUdeviceptr rbIdxD = 0, rbPoseD = 0, rbVelD = 0;
	CUdeviceptr artIdxD = 0, artPosD = 0, artTargetD = 0;
	{
		PxScopedCudaLock lock(*gCudaContextManager);
		ctx->memAlloc(&rbIdxD, nbBodies * sizeof(PxRigidDynamicGPUIndex));
		ctx->memAlloc(&rbPoseD, nbBodies * sizeof(PxTransform));
		ctx->memAlloc(&rbVelD, nbBodies * sizeof(PxVec3));
		ctx->memcpyHtoD(rbIdxD, rbIndices.data(), nbBodies * sizeof(PxRigidDynamicGPUIndex));

		ctx->memAlloc(&artIdxD, sizeof(PxArticulationGPUIndex));
		ctx->memAlloc(&artPosD, sizeof(PxReal));
		ctx->memAlloc(&artTargetD, sizeof(PxReal));
		ctx->memcpyHtoD(artIdxD, &artIndex, sizeof(PxArticulationGPUIndex));
	}

	// Read GPU poses and compare against host-side API.
	scene->getDirectGPUAPI().getRigidDynamicData(reinterpret_cast<void*>(rbPoseD),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(rbIdxD), PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, nbBodies);

	std::vector<PxTransform> gpuPoses(nbBodies);
	{
		PxScopedCudaLock lock(*gCudaContextManager);
		ctx->memcpyDtoH(gpuPoses.data(), rbPoseD, nbBodies * sizeof(PxTransform));
	}

	// Under eENABLE_DIRECT_GPU_API PhysX keeps poses on the GPU and does not sync them back to
	// host PxRigidDynamic::getGlobalPose(). Verify the GPU readback matches analytic free-fall
	// after 30 steps (0.5 s): y = 5.0 - 0.5 * 9.81 * 0.25 = 3.774 m, and all 8 bodies agree.
	PxReal maxFreefallErr = 0.0f;
	PxReal maxSpread = 0.0f;
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		maxFreefallErr = PxMax(maxFreefallErr, PxAbs(gpuPoses[i].p.y - 3.774f));
		maxSpread = PxMax(maxSpread, PxAbs(gpuPoses[i].p.y - gpuPoses[0].p.y));
	}

	// Teleport rigid bodies upward to y=20 with upward velocity +10 m/s via Direct GPU API,
	// and command articulation joint target = +0.6 rad via Direct GPU API.
	std::vector<PxTransform> resetPoses(nbBodies);
	std::vector<PxVec3> resetVels(nbBodies);
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		resetPoses[i] = PxTransform(PxVec3(PxReal(i) * 3.0f, 20.0f, 0.0f));
		resetVels[i] = PxVec3(0.0f, 10.0f, 0.0f);
	}
	const PxReal targetAngle = 0.6f;
	{
		PxScopedCudaLock lock(*gCudaContextManager);
		ctx->memcpyHtoD(rbPoseD, resetPoses.data(), nbBodies * sizeof(PxTransform));
		ctx->memcpyHtoD(rbVelD, resetVels.data(), nbBodies * sizeof(PxVec3));
		ctx->memcpyHtoD(artTargetD, &targetAngle, sizeof(PxReal));
	}

	scene->getDirectGPUAPI().setRigidDynamicData(reinterpret_cast<const void*>(rbPoseD),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(rbIdxD), PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE, nbBodies);
	scene->getDirectGPUAPI().setRigidDynamicData(reinterpret_cast<const void*>(rbVelD),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(rbIdxD), PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, nbBodies);
	scene->getDirectGPUAPI().setArticulationData(reinterpret_cast<const void*>(artTargetD),
		reinterpret_cast<const PxArticulationGPUIndex*>(artIdxD), PxArticulationGPUAPIWriteType::eJOINT_TARGET_POSITION, 1);

	// Step 30 frames (0.5 s): y_expected = 20 + 10*0.5 - 0.5*9.81*0.25 = 23.77 m (freeflight).
	for (int s = 0; s < 30; ++s)
		ok = ok && scene->simulate(1.0f / 60.0f) && scene->fetchResults(true);

	scene->getDirectGPUAPI().getRigidDynamicData(reinterpret_cast<void*>(rbPoseD),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(rbIdxD), PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, nbBodies);
	scene->getDirectGPUAPI().getArticulationData(reinterpret_cast<void*>(artPosD),
		reinterpret_cast<const PxArticulationGPUIndex*>(artIdxD), PxArticulationGPUAPIReadType::eJOINT_POSITION, 1);

	PxReal finalJointPos = 0.0f;
	{
		PxScopedCudaLock lock(*gCudaContextManager);
		ctx->memcpyDtoH(gpuPoses.data(), rbPoseD, nbBodies * sizeof(PxTransform));
		ctx->memcpyDtoH(&finalJointPos, artPosD, sizeof(PxReal));
	}

	PxReal maxResetErr = 0.0f;
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		// Analytic free-flight height after 30 steps (0.5 s) from y0=20, v0=+10, g=-9.81: 23.774 m.
		maxResetErr = PxMax(maxResetErr, PxAbs(gpuPoses[i].p.y - 23.774f));
	}

	std::printf("    freefallErr=%.4f m (spread=%.6f m), postResetY=%.3f m (err=%.4f m), artJointPos=%.3f rad (target=%.2f), reports=%d\n",
		double(maxFreefallErr), double(maxSpread), double(gpuPoses[0].p.y), double(maxResetErr), double(finalJointPos), double(targetAngle),
		gErrorCallback.errors + gErrorCallback.warnings);

	if (gErrorCallback.errors + gErrorCallback.warnings != 0)
	{
		std::printf("    FAIL PhysX reported %d error(s), %d warning(s)\n", gErrorCallback.errors, gErrorCallback.warnings);
		ok = false;
	}
	if (maxFreefallErr > 0.10f || maxSpread > 1e-5f || maxResetErr > 0.10f || !PxIsFinite(finalJointPos) || PxAbs(finalJointPos - targetAngle) > 0.15f)
	{
		std::printf("    FAIL Direct GPU API round-trip check failed\n");
		ok = false;
	}

	{
		PxScopedCudaLock lock(*gCudaContextManager);
		ctx->memFree(rbIdxD);
		ctx->memFree(rbPoseD);
		ctx->memFree(rbVelD);
		ctx->memFree(artIdxD);
		ctx->memFree(artPosD);
		ctx->memFree(artTargetD);
	}
	scene->release();
	dispatcher->release();
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

// ---------------------------------------------------------------------------
// 6. ConvexCore GPU collision (exercises device function pointers)
// ---------------------------------------------------------------------------
bool testConvexCoreCollision()
{
	std::printf("convex-core-collision\n");
	gErrorCallback.errors = gErrorCallback.warnings = 0;

	PxDefaultCpuDispatcher* dispatcher = nullptr;
	PxScene* scene = createGpuScene(dispatcher);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null\n");
		return false;
	}
	scene->addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial));

	const PxReal margin = 0.05f;
	// Stack of two ConvexCore boxes (half-extent 0.5 + margin 0.05 = 0.55; rest y ~ 0.55 and 1.65).
	PxRigidDynamic* boxBot = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)),
		PxConvexCoreGeometry(PxConvexCore::Box(1.0f, 1.0f, 1.0f), margin), *gMaterial, 10.0f);
	PxRigidDynamic* boxTop = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(0.0f, 2.5f, 0.0f)),
		PxConvexCoreGeometry(PxConvexCore::Box(1.0f, 1.0f, 1.0f), margin), *gMaterial, 10.0f);
	// Cylinder lying on its side (axis along X, radius 0.4 + margin 0.05 = 0.45; rest y ~ 0.45).
	PxRigidDynamic* cyl = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(3.0f, 2.0f, 0.0f)),
		PxConvexCoreGeometry(PxConvexCore::Cylinder(1.0f, 0.4f), margin), *gMaterial, 10.0f);
	// Ellipsoid (y semi-axis 0.4 + margin 0.05 = 0.45; rest y ~ 0.45).
	PxRigidDynamic* ell = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(-3.0f, 2.0f, 0.0f)),
		PxConvexCoreGeometry(PxConvexCore::Ellipsoid(0.5f, 0.4f, 0.5f), margin), *gMaterial, 10.0f);
	// Cone standing upright on its base (axis rotated +90 deg around Z so -X base faces -Y; rest y ~ 0.55).
	PxRigidDynamic* cone = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(6.0f, 2.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 0, 1))),
		PxConvexCoreGeometry(PxConvexCore::Cone(1.0f, 0.5f), margin), *gMaterial, 10.0f);

	PxRigidDynamic* actors[5] = {boxBot, boxTop, cyl, ell, cone};
	const PxReal expectY[5] = {0.55f, 1.65f, 0.45f, 0.45f, 0.55f};
	for (PxRigidDynamic* a : actors)
	{
		a->setSolverIterationCounts(16, 1);
		scene->addActor(*a);
	}

	bool ok = true;
	for (int step = 0; step < 180; ++step)
	{
		if (!scene->simulate(1.0f / 60.0f) || !scene->fetchResults(true))
		{
			std::printf("    FAIL simulate/fetchResults failed at step %d\n", step);
			ok = false;
			break;
		}
	}

	PxReal maxYErr = 0.0f, maxSpeed = 0.0f;
	for (int i = 0; i < 5; ++i)
	{
		const PxTransform p = actors[i]->getGlobalPose();
		const PxVec3 v = actors[i]->getLinearVelocity();
		if (!p.p.isFinite() || !p.q.isFinite() || !v.isFinite() || PxAbs(p.q.magnitude() - 1.0f) > 1e-3f)
			ok = false;
		maxYErr = PxMax(maxYErr, PxAbs(p.p.y - expectY[i]));
		maxSpeed = PxMax(maxSpeed, v.magnitude());
	}

	std::printf("    y=[boxBot=%.3f boxTop=%.3f cyl=%.3f ell=%.3f cone=%.3f], maxYErr=%.4f m, maxSpeed=%.3f, reports=%d\n",
		double(boxBot->getGlobalPose().p.y), double(boxTop->getGlobalPose().p.y),
		double(cyl->getGlobalPose().p.y), double(ell->getGlobalPose().p.y),
		double(cone->getGlobalPose().p.y), double(maxYErr), double(maxSpeed),
		gErrorCallback.errors + gErrorCallback.warnings);

	if (gErrorCallback.errors + gErrorCallback.warnings != 0)
	{
		std::printf("    FAIL PhysX reported %d error(s), %d warning(s)\n", gErrorCallback.errors, gErrorCallback.warnings);
		ok = false;
	}
	if (maxYErr > 0.05f || maxSpeed > 0.25f)
	{
		std::printf("    FAIL ConvexCore shapes did not settle at expected heights\n");
		ok = false;
	}

	scene->release();
	dispatcher->release();
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

} // namespace

int main(int argc, char** argv)
{
	for (int i = 1; i < argc; ++i)
		if (!std::strcmp(argv[i], "--verbose"))
			gErrorCallback.verbose = true;

	gFoundation = PxCreateFoundation(PX_PHYSICS_VERSION, gAllocator, gErrorCallback);
	gPhysics = PxCreatePhysics(PX_PHYSICS_VERSION, *gFoundation, PxTolerancesScale(), false, nullptr);
	PxInitExtensions(*gPhysics, nullptr);
	gMaterial = gPhysics->createMaterial(0.5f, 0.5f, 0.1f);

	PxCudaContextManagerDesc cudaDesc;
	gCudaContextManager = PxCreateCudaContextManager(*gFoundation, cudaDesc, nullptr);
	if (!gCudaContextManager || !gCudaContextManager->contextIsValid())
	{
		std::printf("No usable GPU context: GPU-only invariants cannot be tested.\n");
		return 2;
	}
	std::printf("GPU: %s, %d compute units, %.1f GiB\n\n",
		gCudaContextManager->getDeviceName(), gCudaContextManager->getMultiprocessorCount(),
		double(gCudaContextManager->getDeviceTotalMemBytes()) / double(1 << 30));

	int failed = 0;
	if (!testSdfGpuCollision()) ++failed;
	if (!testPbdParticles()) ++failed;
	if (!testDeformableVolume()) ++failed;
	if (!testDeformableSurface()) ++failed;
	if (!testDirectGpuApi()) ++failed;
	if (!testConvexCoreCollision()) ++failed;

	std::printf("\n%d of 6 GPU invariant suites failed\n", failed);

	PxCloseExtensions();
	gPhysics->release();
	gCudaContextManager->release();
	gFoundation->release();
	return failed == 0 ? 0 : 1;
}
