#include <Integrator/VolPathtracingIntegrator.h>

#include <Core/Path.h>
#include <Core/Assert.h>
#include <Core/CUDA.h>
#include <Core/Common.h>
#include <Scene/Components.h>
#include <Scene/Entity.h>
#include <Shape/Shape.h>
#include <Shape/ShapeInstance.h>
#include <Shape/MeshShape.h>
#include <DataStructure/WorkerPool.h>
#include <Emitter/MeshEmitter.h>
#include <Scene/SceneAdapter.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <optix_stubs.h>

#ifndef ATCG_HEADLESS
    #include <imgui.h>
#endif

namespace atcg
{
VolPathtracingIntegrator::VolPathtracingIntegrator(const atcg::ref_ptr<RaytracingContext>& context,
                                                   const Dictionary& dict)
    : Integrator(context, dict)
{
    _use_rr        = dict.getValueOr<bool>("use_rr", true);
    _max_depth     = dict.getValueOr<uint32_t>("max_depth", 512);
    _hide_emitters = dict.getValueOr<bool>("hide_emitters", false);

    initializePipeline(dict);
}

VolPathtracingIntegrator::~VolPathtracingIntegrator() {}

void VolPathtracingIntegrator::initializePipeline(const Dictionary& dict)
{
    _pipeline->addTrianglesHitGroupShader("MeshShape", 0, {"MeshShape_ptx", "__closesthit__mesh"}, {});

    auto scene = dict.getValue<atcg::ref_ptr<Scene>>("scene");

    _optix_scene = SceneAdapter(_context, _pipeline, _sbt)
                       .apply(scene, dict.getValue<uint32_t>("width"), dict.getValue<uint32_t>("height"));

    const std::string ptx_raygen_filename = "VolPathtracingIntegrator_ptx";
    OptixProgramGroup raygen_prog_group   = _pipeline->addRaygenShader({ptx_raygen_filename, "__raygen__rg"});
    OptixProgramGroup miss_prog_group     = _pipeline->addMissShader({ptx_raygen_filename, "__miss__ms"});

    _raygen_index       = _sbt->addRaygenEntry(raygen_prog_group);
    _surface_miss_index = _sbt->addMissEntry(miss_prog_group);

    _pipeline->createPipeline();
    _sbt->createSBT();
}

void VolPathtracingIntegrator::onImGuiRender()
{
#ifndef ATCG_HEADLESS
    _panel.renderPanel(_optix_scene);

    if(_optix_scene->getEnvironmentEmitter())
    {
        _optix_scene->getEnvironmentEmitter()->onImGuiRender();
    }
#endif
}

void VolPathtracingIntegrator::reset()
{
    _frame_counter = 0;
    _optix_scene->getSensor()->getFilm()->clear();
    _optix_scene->getSensor()->markDirty();
}

void VolPathtracingIntegrator::generateRays(Dictionary& in_out_dictionary)
{
    auto torch_stream = at::cuda::getCurrentCUDAStream();

    uint32_t width  = _optix_scene->getSensor()->getFilm()->getWidth();
    uint32_t height = _optix_scene->getSensor()->getFilm()->getHeight();

    torch::Tensor output_entities = torch::zeros({height, width}, atcg::TensorOptions::int32DeviceOptions());

    VolPathtracingParams params;

    params.sensor = _optix_scene->getSensor()->getVPtrTable();

    // The camera can move without rebuilding the scene, so the camera medium is determined each frame
    auto camera                         = _optix_scene->getSensor()->getCamera();
    atcg::ref_ptr<Medium> camera_medium = camera ? _optix_scene->findEnclosingMedium(camera->getPosition()) : nullptr;
    params.camera_medium                = camera_medium ? camera_medium->getVPtrTable() : nullptr;

    params.image_height = height;
    params.image_width  = width;
    params.handle       = _optix_scene->getIAS()->getTraversableHandle();

    params.entity_ids = output_entities.numel() > 0 ? (int32_t*)output_entities.data_ptr() : nullptr;

    params.frame_counter = _frame_counter++;

    params.num_emitters        = _optix_scene->getEmitterVPtrTables().size();
    params.emitters            = _optix_scene->getEmitterVPtrTables().get();
    auto environment_emitter   = _optix_scene->getEnvironmentEmitter();
    params.environment_emitter = environment_emitter ? environment_emitter->getVPtrTable() : nullptr;

    params.surface_trace_params = _pipeline->getRay(0, _surface_miss_index, false);

    params.hide_emitters = _hide_emitters;
    params.use_rr        = _use_rr;
    params.max_depth     = _max_depth;

    _launch_params.upload_async(&params, torch_stream);

    _pipeline->launch((CUdeviceptr)_launch_params.get(),
                      sizeof(VolPathtracingParams),
                      _sbt->getSBT(_raygen_index),
                      width,
                      height,
                      1,
                      torch_stream,
                      false);    // depth

    torch::Tensor output_tensor = _optix_scene->getSensor()->getFilm()->develop();
    in_out_dictionary.setValue("output", output_tensor);
    in_out_dictionary.setValue("entity_ids", output_entities);
}

void VolPathtracingIntegrator::registerIntegrator(IntegratorRegistry::Registry* registry)
{
    ATCG_REGISTER_INTEGRATOR(registry, VolPathtracingIntegrator::getType(), VolPathtracingIntegrator);
}


bool IntegratorSettings<VolPathtracingIntegrator>::renderSettings()
{
    bool updated = false;
#ifndef ATCG_HEADLESS
    updated = ImGui::DragInt("Max Depth", (int*)&_max_depth, 1.0f, 1, INT_MAX) || updated;
    updated = ImGui::Checkbox("Use Russian Roulette", &_use_rr) || updated;
    updated = ImGui::Checkbox("Hide Emitters", &_hide_emitters) || updated;
#endif
    return updated;
}

atcg::Dictionary IntegratorSettings<VolPathtracingIntegrator>::toDictionary() const
{
    atcg::Dictionary dict;
    dict.setUInt32("max_depth", _max_depth);
    dict.setValue("use_rr", _use_rr);
    dict.setValue("hide_emitters", _hide_emitters);
    return dict;
}

nlohmann::json IntegratorSettings<VolPathtracingIntegrator>::toJson() const
{
    static nlohmann::json j;
    j["use_rr"]        = _use_rr;
    j["max_depth"]     = _max_depth;
    j["hide_emitters"] = _hide_emitters;
    return j;
}

void IntegratorSettings<VolPathtracingIntegrator>::fromJson(const nlohmann::json& j)
{
    _use_rr        = j.value("use_rr", true);
    _max_depth     = j.value("max_depth", 512);
    _hide_emitters = j.value("hide_emitters", false);
}

}    // namespace atcg