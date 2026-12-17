// Copyright (c) 2026 Youhana Sheriff
// SPDX-License-Identifier: Apache-2.0
//
// Runs the same rigid-body and reduced-coordinate articulation scenes on PhysX's CPU
// pipeline and on its GPU pipeline, comparing poses, velocities and mass-weighted
// centre of mass across intermediate and final checkpoints.
//
// This file is part of the HIP port and is not part of upstream PhysX.
//
// There is no NVIDIA GPU to compare against, so the CPU pipeline is the reference. The two
// pipelines use different solver orderings and are not bit-identical even on NVIDIA
// hardware, so each scene is compared with a tolerance that fits how sensitive it is:
// tight for ballistic motion, articulations and bodies at rest, looser for chaotic impacts.
//
// usage: cpu_gpu_compare [--tgs] [--verbose]
// exit code 0 when every scene passes.

#include "PxPhysicsAPI.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;

namespace
{

PxDefaultAllocator gAllocator;

// Counts what PhysX reports, so a GPU run that silently fell back to the CPU or hit a
// kernel failure is caught even when the numbers look plausible.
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
		if (verbose || isError || errors + warnings <= 5)
			std::printf("    [physx %s] %s (%s:%d)\n", isError ? "error" : "warning", message, file, line);
	}
};

CountingErrorCallback gErrorCallback;
PxFoundation* gFoundation = nullptr;
PxPhysics* gPhysics = nullptr;
PxCudaContextManager* gCudaContextManager = nullptr;
PxMaterial* gMaterial = nullptr;

struct BodyState
{
	PxTransform pose;
	PxVec3 linearVelocity;
	PxVec3 angularVelocity;
	PxReal mass;
};

struct Checkpoint
{
	PxU32 step;
	std::vector<BodyState> bodies;
};

struct RunResult
{
	bool ok = false;
	double secondsPerStep = 0.0;
	std::vector<Checkpoint> checkpoints;
};

struct Scene
{
	const char* name;
	void (*build)(PxScene&, std::vector<PxRigidBody*>&);
	PxU32 steps;
	// Per-body limits on the CPU/GPU difference (worst across all checkpoints).
	// A negative limit means "not bounded individually".
	PxReal maxPositionError;     // metres
	PxReal maxRotationError;     // radians
	PxReal maxLinearVelError;    // m/s
	PxReal maxAngularVelError;   // rad/s
	// Aggregate limit on mass-weighted centre of mass.
	PxReal maxCentreOfMassError; // metres
	// Solver position iterations per body/articulation.
	PxU32 positionIterations;
};

PxU32 gPositionIterations = 4;

PxRigidDynamic* addBody(PxScene& scene, std::vector<PxRigidBody*>& tracked, const PxTransform& pose, const PxGeometry& geometry, PxReal density, const PxVec3& linVel = PxVec3(0), const PxVec3& angVel = PxVec3(0))
{
	PxRigidDynamic* body = PxCreateDynamic(*gPhysics, pose, geometry, *gMaterial, density);
	body->setLinearVelocity(linVel);
	body->setAngularVelocity(angVel);
	body->setSolverIterationCounts(gPositionIterations, 1);
	scene.addActor(*body);
	tracked.push_back(body);
	return body;
}

void addGround(PxScene& scene)
{
	scene.addActor(*PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial));
}

// Bodies in free flight: no contacts, so this isolates integration.
void buildBallistic(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	for (PxU32 i = 0; i < 64; ++i)
	{
		const PxReal f = PxReal(i);
		const PxVec3 position((PxReal(i % 8) - 3.5f) * 15.0f, 50.0f + PxSin(f) * 5.0f, (PxReal(i / 8) - 3.5f) * 15.0f);
		const PxVec3 linVel(PxSin(f * 1.3f) * 2.0f, 5.0f + PxCos(f) * 3.0f, PxSin(f * 0.4f));
		const PxVec3 angVel(PxCos(f * 0.9f), PxSin(f * 0.3f) * 2.0f, PxCos(f * 1.7f));
		if (i % 3 == 0)
			addBody(scene, tracked, PxTransform(position), PxBoxGeometry(0.5f, 0.3f, 0.2f), 10.0f, linVel, angVel);
		else if (i % 3 == 1)
			addBody(scene, tracked, PxTransform(position), PxSphereGeometry(0.4f), 10.0f, linVel, angVel);
		else
			addBody(scene, tracked, PxTransform(position), PxCapsuleGeometry(0.2f, 0.5f), 10.0f, linVel, angVel);
	}
}

// One sphere falling from rest with nothing to hit: the smallest possible integration check.
void buildFreefall(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	addBody(scene, tracked, PxTransform(PxVec3(0, 100, 0)), PxSphereGeometry(0.5f), 10.0f);
}

// Separated bodies dropped a short way onto the ground: broad phase, narrow phase for
// each shape type against a plane, contact solve, and coming to rest.
void buildDropAndSettle(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	addGround(scene);
	for (PxU32 i = 0; i < 10; ++i)
	{
		for (PxU32 j = 0; j < 10; ++j)
		{
			const PxVec3 position(PxReal(i) * 4.0f, 1.5f, PxReal(j) * 4.0f);
			const PxU32 kind = (i + j) % 3;
			if (kind == 0)
				addBody(scene, tracked, PxTransform(position), PxBoxGeometry(0.5f, 0.5f, 0.5f), 10.0f);
			else if (kind == 1)
				addBody(scene, tracked, PxTransform(position), PxSphereGeometry(0.5f), 10.0f);
			else
				addBody(scene, tracked, PxTransform(position, PxQuat(PxHalfPi, PxVec3(0, 0, 1))), PxCapsuleGeometry(0.3f, 0.4f), 10.0f);
		}
	}
}

// A pyramid of boxes that should stay standing: box-box contact manifolds and stack solve.
void buildPyramid(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	addGround(scene);
	const PxU32 size = 12;
	const PxReal h = 0.5f;
	for (PxU32 i = 0; i < size; ++i)
		for (PxU32 j = 0; j < size - i; ++j)
			addBody(scene, tracked, PxTransform(PxVec3(PxReal(j * 2) - PxReal(size - i), PxReal(i * 2 + 1), 0) * h), PxBoxGeometry(h, h, h), 10.0f);
}

// A heavy ball thrown into a wall of pyramids: chaotic, so aggregates and bounds are checked.
void buildImpact(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	addGround(scene);
	const PxU32 size = 10;
	const PxReal h = 0.5f;
	for (PxU32 s = 0; s < 4; ++s)
		for (PxU32 i = 0; i < size; ++i)
			for (PxU32 j = 0; j < size - i; ++j)
				addBody(scene, tracked, PxTransform(PxVec3(PxReal(j * 2) - PxReal(size - i), PxReal(i * 2 + 1), -PxReal(s) * 4.0f) * h), PxBoxGeometry(h, h, h), 10.0f);
	addBody(scene, tracked, PxTransform(PxVec3(0, 6, 30)), PxSphereGeometry(1.5f), 100.0f, PxVec3(0, -3, -40));
}

// A hanging chain on spherical joints, swinging: joint constraints in the GPU solver.
void buildChain(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	const PxU32 links = 12;
	const PxReal halfLength = 0.5f;
	PxRigidStatic* anchor = gPhysics->createRigidStatic(PxTransform(PxVec3(0, 20, 0)));
	scene.addActor(*anchor);
	PxRigidActor* previous = anchor;
	PxVec3 previousAttach(0, 0, 0);
	for (PxU32 i = 0; i < links; ++i)
	{
		const PxVec3 centre(halfLength + PxReal(i) * 2.0f * halfLength, 20.0f, 0.0f);
		PxRigidDynamic* link = addBody(scene, tracked, PxTransform(centre), PxBoxGeometry(halfLength, 0.1f, 0.1f), 5.0f);
		PxSphericalJointCreate(*gPhysics, previous, PxTransform(previousAttach), link, PxTransform(PxVec3(-halfLength, 0, 0)));
		previous = link;
		previousAttach = PxVec3(halfLength, 0, 0);
	}
}

// Fixed-base 5-link reduced-coordinate articulation swinging horizontally under gravity.
void buildArticulationPendulum(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	PxArticulationReducedCoordinate* art = gPhysics->createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(gPositionIterations, 1);

	const PxReal halfLen = 0.5f;
	PxArticulationLink* base = art->createLink(nullptr, PxTransform(PxVec3(0.0f, 12.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.2f, 0.2f, 0.2f), *gMaterial);
	PxRigidBodyExt::updateMassAndInertia(*base, 10.0f);
	tracked.push_back(base);

	PxArticulationLink* parent = base;
	PxVec3 parentOffset(0.2f, 0.0f, 0.0f);
	for (PxU32 i = 0; i < 5; ++i)
	{
		const PxVec3 centre(0.2f + halfLen + PxReal(i) * 2.0f * halfLen, 12.0f, 0.0f);
		PxArticulationLink* link = art->createLink(parent, PxTransform(centre));
		PxRigidActorExt::createExclusiveShape(*link, PxBoxGeometry(halfLen, 0.1f, 0.1f), *gMaterial);
		PxRigidBodyExt::updateMassAndInertia(*link, 5.0f);
		link->setLinearDamping(0.05f);
		link->setAngularDamping(0.05f);

		PxArticulationJointReducedCoordinate* joint = link->getInboundJoint();
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setParentPose(PxTransform(parentOffset));
		joint->setChildPose(PxTransform(PxVec3(-halfLen, 0.0f, 0.0f)));
		joint->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);

		tracked.push_back(link);
		parent = link;
		parentOffset = PxVec3(halfLen, 0.0f, 0.0f);
	}
	scene.addArticulation(*art);
}

// Fixed-base 4-link reduced-coordinate articulation with joint limits and PD position drives.
void buildArticulationDriven(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	PxArticulationReducedCoordinate* art = gPhysics->createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(gPositionIterations, 1);

	const PxReal halfLen = 0.5f;
	PxArticulationLink* base = art->createLink(nullptr, PxTransform(PxVec3(0.0f, 10.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.2f, 0.2f, 0.2f), *gMaterial);
	PxRigidBodyExt::updateMassAndInertia(*base, 10.0f);
	tracked.push_back(base);

	PxArticulationLink* parent = base;
	PxVec3 parentOffset(0.2f, 0.0f, 0.0f);
	const PxReal targets[4] = {0.4f, -0.6f, 0.5f, -0.3f};
	for (PxU32 i = 0; i < 4; ++i)
	{
		const PxVec3 centre(0.2f + halfLen + PxReal(i) * 2.0f * halfLen, 10.0f, 0.0f);
		PxArticulationLink* link = art->createLink(parent, PxTransform(centre));
		PxRigidActorExt::createExclusiveShape(*link, PxBoxGeometry(halfLen, 0.1f, 0.1f), *gMaterial);
		PxRigidBodyExt::updateMassAndInertia(*link, 5.0f);

		PxArticulationJointReducedCoordinate* joint = link->getInboundJoint();
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setParentPose(PxTransform(parentOffset));
		joint->setChildPose(PxTransform(PxVec3(-halfLen, 0.0f, 0.0f)));
		joint->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		joint->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-0.8f, 0.8f));
		joint->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(800.0f, 40.0f, PxPerformanceEnvelope(500.0f)));
		joint->setDriveTarget(PxArticulationAxis::eSWING2, targets[i]);

		tracked.push_back(link);
		parent = link;
		parentOffset = PxVec3(halfLen, 0.0f, 0.0f);
	}
	scene.addArticulation(*art);
}

// Floating-base articulation (chassis + 4 driven legs) dropped onto the ground plane:
// exercises floating-base Featherstone dynamics, joint limits/drives and ground contacts.
void buildArticulationFloating(PxScene& scene, std::vector<PxRigidBody*>& tracked)
{
	addGround(scene);
	PxArticulationReducedCoordinate* art = gPhysics->createArticulationReducedCoordinate();
	art->setSolverIterationCounts(gPositionIterations, 1);

	const PxVec3 rootPos(0.0f, 2.5f, 0.0f);
	PxArticulationLink* chassis = art->createLink(nullptr, PxTransform(rootPos));
	PxRigidActorExt::createExclusiveShape(*chassis, PxBoxGeometry(0.8f, 0.2f, 0.4f), *gMaterial);
	PxRigidBodyExt::updateMassAndInertia(*chassis, 10.0f);
	tracked.push_back(chassis);

	const PxReal legHalf = 0.4f;
	const PxVec3 corners[4] = {
		PxVec3( 0.7f, -0.2f,  0.35f),
		PxVec3( 0.7f, -0.2f, -0.35f),
		PxVec3(-0.7f, -0.2f,  0.35f),
		PxVec3(-0.7f, -0.2f, -0.35f),
	};
	for (PxU32 i = 0; i < 4; ++i)
	{
		const PxVec3 legCentre = rootPos + corners[i] + PxVec3(0.0f, -legHalf, 0.0f);
		PxArticulationLink* leg = art->createLink(chassis, PxTransform(legCentre));
		PxRigidActorExt::createExclusiveShape(*leg, PxBoxGeometry(0.1f, legHalf, 0.1f), *gMaterial);
		PxRigidBodyExt::updateMassAndInertia(*leg, 5.0f);

		PxArticulationJointReducedCoordinate* joint = leg->getInboundJoint();
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setParentPose(PxTransform(corners[i]));
		joint->setChildPose(PxTransform(PxVec3(0.0f, legHalf, 0.0f)));
		joint->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		joint->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-0.5f, 0.5f));
		joint->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(400.0f, 30.0f, PxPerformanceEnvelope(300.0f)));
		joint->setDriveTarget(PxArticulationAxis::eSWING2, 0.0f);

		tracked.push_back(leg);
	}
	scene.addArticulation(*art);
}

std::vector<BodyState> captureStates(const std::vector<PxRigidBody*>& tracked)
{
	std::vector<BodyState> states;
	states.reserve(tracked.size());
	for (PxRigidBody* body : tracked)
	{
		BodyState state;
		state.pose = body->getGlobalPose();
		state.linearVelocity = body->getLinearVelocity();
		state.angularVelocity = body->getAngularVelocity();
		state.mass = body->getMass();
		states.push_back(state);
	}
	return states;
}

RunResult runScene(const Scene& sceneDef, bool gpu, bool tgs)
{
	RunResult result;
	PxSceneDesc desc(gPhysics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(4);
	desc.cpuDispatcher = dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.flags |= PxSceneFlag::eENABLE_PCM;
	desc.solverType = tgs ? PxSolverType::eTGS : PxSolverType::ePGS;
	if (gpu)
	{
		desc.cudaContextManager = gCudaContextManager;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
	}

	PxScene* scene = gPhysics->createScene(desc);
	if (!scene)
	{
		std::printf("    FAIL createScene returned null (%s)\n", gpu ? "gpu" : "cpu");
		dispatcher->release();
		return result;
	}

	std::vector<PxRigidBody*> tracked;
	gPositionIterations = sceneDef.positionIterations;
	sceneDef.build(*scene, tracked);

	const PxU32 cp1 = PxMax(PxU32(1), sceneDef.steps / 3);
	const PxU32 cp2 = PxMax(cp1 + 1, (sceneDef.steps * 2) / 3);
	const PxU32 cp3 = sceneDef.steps;

	bool simOk = true;
	const PxU64 start = PxTime::getCurrentCounterValue();
	for (PxU32 step = 1; step <= sceneDef.steps; ++step)
	{
		if (!scene->simulate(1.0f / 60.0f) || !scene->fetchResults(true))
		{
			std::printf("    FAIL simulate/fetchResults failed at step %u (%s)\n", step, gpu ? "gpu" : "cpu");
			simOk = false;
			break;
		}
		if (step == cp1 || step == cp2 || step == cp3)
		{
			Checkpoint cp;
			cp.step = step;
			cp.bodies = captureStates(tracked);
			result.checkpoints.push_back(std::move(cp));
		}
	}
	const PxU64 end = PxTime::getCurrentCounterValue();
	result.secondsPerStep = double(PxTime::getCounterFrequency().toTensOfNanos(end - start)) * 1e-8 / double(sceneDef.steps);
	result.ok = simOk && !tracked.empty();

	scene->release();
	dispatcher->release();
	return result;
}

bool isFinite(const BodyState& s)
{
	return s.pose.p.isFinite() && s.pose.q.isFinite() && s.linearVelocity.isFinite() && s.angularVelocity.isFinite() && PxIsFinite(s.mass);
}

bool compareScene(const Scene& sceneDef, bool tgs)
{
	gErrorCallback.errors = gErrorCallback.warnings = 0;
	const RunResult cpu = runScene(sceneDef, false, tgs);
	const int cpuReports = gErrorCallback.errors + gErrorCallback.warnings;
	const RunResult gpu = runScene(sceneDef, true, tgs);
	const int gpuReports = gErrorCallback.errors + gErrorCallback.warnings - cpuReports;

	const PxU32 bodyCount = (!cpu.checkpoints.empty()) ? PxU32(cpu.checkpoints.back().bodies.size()) : 0;
	std::printf("%-22s %4u bodies %4u steps  cpu %7.2f ms/step  gpu %7.2f ms/step\n",
		sceneDef.name, bodyCount, sceneDef.steps, cpu.secondsPerStep * 1e3, gpu.secondsPerStep * 1e3);

	bool ok = true;
	if (!cpu.ok || !gpu.ok)
	{
		std::printf("    FAIL run failed (cpu.ok=%d gpu.ok=%d)\n", int(cpu.ok), int(gpu.ok));
		return false;
	}
	if (cpu.checkpoints.size() != gpu.checkpoints.size() || cpu.checkpoints.empty())
	{
		std::printf("    FAIL checkpoint count differs: cpu %zu, gpu %zu\n", cpu.checkpoints.size(), gpu.checkpoints.size());
		return false;
	}
	if (cpuReports != 0)
	{
		std::printf("    FAIL PhysX reported %d problem(s) during the CPU run\n", cpuReports);
		ok = false;
	}
	if (gpuReports != 0)
	{
		std::printf("    FAIL PhysX reported %d problem(s) during the GPU run\n", gpuReports);
		ok = false;
	}

	PxReal worstPos = 0, worstRot = 0, worstLinVel = 0, worstAngVel = 0, worstCentre = 0;
	PxReal worstQuatNormErr = 0;
	PxReal finalCpuMinY = PX_MAX_F32, finalGpuMinY = PX_MAX_F32;
	PxU32 nonFinite = 0;
	bool sank = false;

	for (size_t c = 0; c < cpu.checkpoints.size(); ++c)
	{
		const auto& cBodies = cpu.checkpoints[c].bodies;
		const auto& gBodies = gpu.checkpoints[c].bodies;
		if (cBodies.size() != gBodies.size() || cBodies.empty())
		{
			std::printf("    FAIL body count differs at step %u: cpu %zu, gpu %zu\n",
				cpu.checkpoints[c].step, cBodies.size(), gBodies.size());
			return false;
		}

		PxVec3 cpuWeightedPos(0), gpuWeightedPos(0);
		PxReal totalMass = 0;
		PxReal cpuMinY = PX_MAX_F32, gpuMinY = PX_MAX_F32;

		for (size_t i = 0; i < cBodies.size(); ++i)
		{
			if (!isFinite(gBodies[i]) || !isFinite(cBodies[i]))
			{
				++nonFinite;
				continue;
			}
			worstQuatNormErr = PxMax(worstQuatNormErr, PxAbs(cBodies[i].pose.q.magnitude() - 1.0f));
			worstQuatNormErr = PxMax(worstQuatNormErr, PxAbs(gBodies[i].pose.q.magnitude() - 1.0f));

			worstPos = PxMax(worstPos, (cBodies[i].pose.p - gBodies[i].pose.p).magnitude());
			const PxQuat delta = cBodies[i].pose.q.getConjugate() * gBodies[i].pose.q;
			const PxReal angle = 2.0f * PxAcos(PxMin(1.0f, PxAbs(delta.w)));
			worstRot = PxMax(worstRot, angle);
			worstLinVel = PxMax(worstLinVel, (cBodies[i].linearVelocity - gBodies[i].linearVelocity).magnitude());
			worstAngVel = PxMax(worstAngVel, (cBodies[i].angularVelocity - gBodies[i].angularVelocity).magnitude());

			const PxReal w = (cBodies[i].mass > 0.0f) ? cBodies[i].mass : 1.0f;
			cpuWeightedPos += cBodies[i].pose.p * w;
			gpuWeightedPos += gBodies[i].pose.p * w;
			totalMass += w;

			cpuMinY = PxMin(cpuMinY, cBodies[i].pose.p.y);
			gpuMinY = PxMin(gpuMinY, gBodies[i].pose.p.y);
		}

		const PxReal invMass = totalMass > 0.0f ? (1.0f / totalMass) : 1.0f;
		const PxReal centreErr = ((cpuWeightedPos - gpuWeightedPos) * invMass).magnitude();
		worstCentre = PxMax(worstCentre, centreErr);
		if (gpuMinY < cpuMinY - 0.1f)
			sank = true;
		if (c + 1 == cpu.checkpoints.size())
		{
			finalCpuMinY = cpuMinY;
			finalGpuMinY = gpuMinY;
		}
	}

	std::printf("    worst(%zu cps): pos %.6f m, rot %.6f rad, linVel %.4f m/s, angVel %.4f rad/s, com %.6f m, minY cpu %.3f gpu %.3f\n",
		cpu.checkpoints.size(), double(worstPos), double(worstRot), double(worstLinVel), double(worstAngVel),
		double(worstCentre), double(finalCpuMinY), double(finalGpuMinY));

	if (sank)
	{
		std::printf("    FAIL a body sank on the GPU below CPU lowest - 0.1 m (final cpu %.3f gpu %.3f)\n",
			double(finalCpuMinY), double(finalGpuMinY));
		ok = false;
	}
	if (nonFinite)
	{
		std::printf("    FAIL %u body-checkpoint samples have non-finite state\n", nonFinite);
		ok = false;
	}
	if (worstQuatNormErr > 1e-3f)
	{
		std::printf("    FAIL quaternion normalization error %.6f > 1e-3\n", double(worstQuatNormErr));
		ok = false;
	}
	if (sceneDef.maxPositionError >= 0 && worstPos > sceneDef.maxPositionError)
	{
		std::printf("    FAIL position diff %.6f above %.4f m\n", double(worstPos), double(sceneDef.maxPositionError));
		ok = false;
	}
	if (sceneDef.maxRotationError >= 0 && worstRot > sceneDef.maxRotationError)
	{
		std::printf("    FAIL rotation diff %.6f above %.4f rad\n", double(worstRot), double(sceneDef.maxRotationError));
		ok = false;
	}
	if (sceneDef.maxLinearVelError >= 0 && worstLinVel > sceneDef.maxLinearVelError)
	{
		std::printf("    FAIL linear velocity diff %.4f above %.4f m/s\n", double(worstLinVel), double(sceneDef.maxLinearVelError));
		ok = false;
	}
	if (sceneDef.maxAngularVelError >= 0 && worstAngVel > sceneDef.maxAngularVelError)
	{
		std::printf("    FAIL angular velocity diff %.4f above %.4f rad/s\n", double(worstAngVel), double(sceneDef.maxAngularVelError));
		ok = false;
	}
	if (sceneDef.maxCentreOfMassError >= 0 && worstCentre > sceneDef.maxCentreOfMassError)
	{
		std::printf("    FAIL mass-weighted centre-of-mass diff %.6f above %.4f m\n", double(worstCentre), double(sceneDef.maxCentreOfMassError));
		ok = false;
	}
	std::printf("    %s\n", ok ? "PASS" : "FAIL");
	return ok;
}

} // namespace

int main(int argc, char** argv)
{
	bool tgs = false;
	for (int i = 1; i < argc; ++i)
	{
		if (!std::strcmp(argv[i], "--tgs")) tgs = true;
		if (!std::strcmp(argv[i], "--verbose")) gErrorCallback.verbose = true;
	}

	gFoundation = PxCreateFoundation(PX_PHYSICS_VERSION, gAllocator, gErrorCallback);
	gPhysics = PxCreatePhysics(PX_PHYSICS_VERSION, *gFoundation, PxTolerancesScale(), false, nullptr);
	PxInitExtensions(*gPhysics, nullptr);
	gMaterial = gPhysics->createMaterial(0.5f, 0.5f, 0.1f);

	PxCudaContextManagerDesc cudaDesc;
	gCudaContextManager = PxCreateCudaContextManager(*gFoundation, cudaDesc, nullptr);
	if (!gCudaContextManager || !gCudaContextManager->contextIsValid())
	{
		std::printf("No usable GPU context: the GPU pipeline cannot be tested.\n");
		return 2;
	}
	std::printf("GPU: %s, %d compute units, %.1f GiB\nsolver: %s\n\n", gCudaContextManager->getDeviceName(), gCudaContextManager->getMultiprocessorCount(),
		double(gCudaContextManager->getDeviceTotalMemBytes()) / double(1 << 30), tgs ? "TGS" : "PGS");

	const Scene scenes[] = {
		// name                     build                      steps  pos     rot     linVel  angVel  com     iters
		{"freefall",                buildFreefall,             120,   1e-3f,  1e-3f,  1e-3f,  1e-3f,  1e-3f,  4},
		{"ballistic",               buildBallistic,            120,   2e-3f,  2e-3f,  5e-3f,  5e-3f,  1e-3f,  4},
		{"drop-and-settle",         buildDropAndSettle,        240,   2e-2f,  -1.0f,  5e-2f,  -1.0f,  1e-2f,  4},
		{"pyramid",                 buildPyramid,              240,   0.15f,  5e-2f,  0.25f,  0.25f,  5e-2f,  4},
		{"pyramid-converged",       buildPyramid,              240,   2e-2f,  1e-2f,  5e-2f,  5e-2f,  5e-3f,  64},
		{"chain",                   buildChain,                240,   -1.0f,  -1.0f,  -1.0f,  -1.0f,  0.25f,  4},
		{"chain-converged",         buildChain,                240,   5e-2f,  5e-2f,  0.25f,  0.50f,  2e-2f,  64},
		// Chaotic collision: individual bodies diverge after first contact; verify aggregate CoM,
		// unit quaternions, finite state, no sinking, and zero PhysX errors.
		{"impact",                  buildImpact,               240,   -1.0f,  -1.0f,  -1.0f,  -1.0f,  2.5f,   4},
		// Reduced-coordinate articulations (Featherstone solver on GPU vs CPU).
		// Pendulum runs 120 steps (2 s): CPU and GPU agree to ~4 um in PGS before the
		// 5-link pendulum enters chaotic whip-snap around step 150.
		{"articulation-pendulum",   buildArticulationPendulum, 120,   1e-2f,  2e-2f,  0.10f,  0.20f,  5e-3f,  16},
		{"articulation-driven",     buildArticulationDriven,   180,   1e-2f,  2e-2f,  0.10f,  0.20f,  5e-3f,  16},
		{"articulation-floating",   buildArticulationFloating, 180,   3e-2f,  5e-2f,  0.25f,  0.50f,  2e-2f,  16},
	};

	int failed = 0;
	for (const Scene& scene : scenes)
		if (!compareScene(scene, tgs))
			++failed;

	std::printf("\n%d of %d scenes failed\n", failed, int(sizeof(scenes) / sizeof(scenes[0])));

	PxCloseExtensions();
	gPhysics->release();
	gCudaContextManager->release();
	gFoundation->release();
	return failed == 0 ? 0 : 1;
}
