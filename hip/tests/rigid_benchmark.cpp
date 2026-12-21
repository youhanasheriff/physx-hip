// Copyright (c) 2026 Youhana Sheriff
// SPDX-License-Identifier: Apache-2.0
//
// Paired wall-clock measurements for hip/scripts/benchmark.py.
#include "PxPhysicsAPI.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace physx;

namespace
{
constexpr unsigned warmup = 30, steps = 120;
constexpr float dt = 1.0f / 60;
constexpr float half = 0.4f;
using Clock = std::chrono::steady_clock;

struct Errors : PxErrorCallback
{
	std::atomic<bool> reported{false};
	void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
	{
		reported = true;
		std::fprintf(stderr, "PhysX %d: %s (%s:%d)\n", int(code), message, file, line);
	}
};

bool measure(PxPhysics& physics, PxMaterial& material, PxCpuDispatcher& dispatcher,
             PxCudaContextManager* gpu, bool tgs, bool contacts, unsigned count, double& ms)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0, -9.81f, 0);
	desc.cpuDispatcher = &dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.flags |= PxSceneFlag::eENABLE_PCM;
	desc.solverType = tgs ? PxSolverType::eTGS : PxSolverType::ePGS;
	if (gpu)
	{
		desc.cudaContextManager = gpu;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
	}
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;
	bool ok = scene->getFlags().isSet(PxSceneFlag::eENABLE_GPU_DYNAMICS) == bool(gpu)
	       && (scene->getBroadPhaseType() == PxBroadPhaseType::eGPU) == bool(gpu);
	if (contacts)
	{
		// A box floor keeps the narrow phase on the GPU for box-box pairs.
		auto* floor = PxCreateStatic(physics, PxTransform(PxVec3(0, -1, 0)), PxBoxGeometry(150, 1, 150), material);
		if (floor)
			scene->addActor(*floor);
		else
			ok = false;
	}

	std::vector<PxRigidDynamic*> bodies;
	for (unsigned i = 0; ok && i < count; ++i)
	{
		PxVec3 p(float(i % 128) - 64, contacts ? half : 50, float(i / 128) - 32);
		auto* body = PxCreateDynamic(physics, PxTransform(p), PxBoxGeometry(half, half, half), material, 1);
		if (!body)
		{
			ok = false;
			break;
		}
		body->setSolverIterationCounts(4, 1);
		body->setSleepThreshold(0);
		scene->addActor(*body);
		bodies.push_back(body);
	}

	auto advance = [&]() { return scene->simulate(dt) && scene->fetchResults(true); };
	for (unsigned i = 0; ok && i < warmup; ++i)
		ok = advance();
	const auto start = Clock::now();
	for (unsigned i = 0; ok && i < steps; ++i)
		ok = advance();
	ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / steps;

	// Semi-implicit Euler free fall, or resting on the box floor. Reject sleeping
	// bodies so a cheaper idle scene cannot be mistaken for active contacts.
	const float n = warmup + steps;
	// TGS integrates gravity in four position substeps per frame.
	const float h = tgs ? dt / 4 : dt;
	const float height = contacts ? half : 50 - 9.81f * (dt * n) * (dt * n + h) / 2;
	for (auto* body : bodies)
	{
		const auto pose = body->getGlobalPose();
		if (body->isSleeping() || !pose.isValid() || !body->getLinearVelocity().isFinite() ||
		    !body->getAngularVelocity().isFinite() || std::abs(pose.p.y - height) > 0.01f)
		{
			std::fprintf(stderr, "Invalid final state: y=%g expected=%g sleeping=%d\n",
			             pose.p.y, height, int(body->isSleeping()));
			ok = false;
			break;
		}
	}
	scene->release();
	return ok && ms > 0;
}
}

int main()
{
	PxDefaultAllocator allocator;
	Errors errors;
	auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
	if (!foundation) return 2;
	auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
	if (!physics || !PxInitExtensions(*physics, nullptr)) return 2;
	PxCudaContextManagerDesc desc;
	auto* gpu = PxCreateCudaContextManager(*foundation, desc, nullptr);
	if (!gpu || !gpu->contextIsValid())
	{
		std::fprintf(stderr, "A valid HIP device is required.\n");
		return 2;
	}
	auto* dispatcher = PxDefaultCpuDispatcherCreate(4);
	auto* material = physics->createMaterial(0.5f, 0.5f, 0);
	if (!dispatcher || !material) return 2;
	std::printf("Device: %s\n", gpu->getDeviceName());
	for (bool tgs : {false, true})
	for (bool contacts : {false, true})
	for (unsigned count : {64u, 1024u, 8192u})
	for (unsigned trial = 0; trial < 5; ++trial)
	{
		double cpuMs, hipMs;
		for (unsigned side = 0; side < 2; ++side)
		{
			const bool useHip = (side + trial) % 2;
			if (!measure(*physics, *material, *dispatcher, useHip ? gpu : nullptr,
			             tgs, contacts, count, useHip ? hipMs : cpuMs) || errors.reported)
			{
				std::fprintf(stderr, "Failed %s %s %s count=%u trial=%u\n", useHip ? "HIP" : "CPU",
				             tgs ? "TGS" : "PGS", contacts ? "contacts" : "freefall", count, trial);
				return 1;
			}
		}
		std::printf("sample,%s,%s,%u,%u,%.9f,%.9f\n", tgs ? "TGS" : "PGS",
		            contacts ? "contacts" : "freefall", count, trial, cpuMs, hipMs);
		std::fflush(stdout);
	}
	material->release();
	dispatcher->release();
	PxCloseExtensions();
	physics->release();
	gpu->release();
	foundation->release();
	return errors.reported ? 1 : 0;
}
