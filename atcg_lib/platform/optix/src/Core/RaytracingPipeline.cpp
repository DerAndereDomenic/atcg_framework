#include <Core/RaytracingPipeline.h>

#include <Core/Common.h>
#include <Core/Path.h>

#include <filesystem>
#include <unordered_map>

#include <optix_stubs.h>

struct OptixProgramGroupEntryKey
{
    OptixModule module = nullptr;
    std::string entryname;

    OptixProgramGroupEntryKey() = default;
    OptixProgramGroupEntryKey(OptixModule _module, const char* _entryname)
        : module {_module},
          entryname {_entryname != nullptr ? _entryname : ""}
    {
    }

    bool operator==(const OptixProgramGroupEntryKey& other) const
    {
        return module == other.module && entryname == other.entryname;
    }
};

struct OptixProgramGroupDescKey
{
    OptixProgramGroupKind kind;
    unsigned int flags = 0;

    std::array<OptixProgramGroupEntryKey, 3> entryPoints;

    OptixProgramGroupDescKey() = default;
    OptixProgramGroupDescKey(const OptixProgramGroupDesc& desc) : kind {desc.kind}, flags {desc.flags}
    {
        switch(kind)
        {
            case OPTIX_PROGRAM_GROUP_KIND_RAYGEN:
                entryPoints[0] = {desc.raygen.module, desc.raygen.entryFunctionName};
                break;
            case OPTIX_PROGRAM_GROUP_KIND_MISS:
                entryPoints[0] = {desc.miss.module, desc.miss.entryFunctionName};
                break;
            case OPTIX_PROGRAM_GROUP_KIND_EXCEPTION:
                entryPoints[0] = {desc.exception.module, desc.exception.entryFunctionName};
                break;
            case OPTIX_PROGRAM_GROUP_KIND_HITGROUP:
                entryPoints[0] = {desc.hitgroup.moduleCH, desc.hitgroup.entryFunctionNameCH};
                entryPoints[1] = {desc.hitgroup.moduleAH, desc.hitgroup.entryFunctionNameAH};
                entryPoints[2] = {desc.hitgroup.moduleIS, desc.hitgroup.entryFunctionNameIS};
                break;
            case OPTIX_PROGRAM_GROUP_KIND_CALLABLES:
                entryPoints[0] = {desc.callables.moduleDC, desc.callables.entryFunctionNameDC};
                entryPoints[1] = {desc.callables.moduleCC, desc.callables.entryFunctionNameCC};
                break;
        }
    }

    bool operator==(const OptixProgramGroupDescKey& other) const
    {
        return kind == other.kind && flags == other.flags && entryPoints[0] == other.entryPoints[0] &&
               entryPoints[1] == other.entryPoints[1] && entryPoints[2] == other.entryPoints[2];
    }
};


template<typename T>
inline void hash_combine(std::size_t& s, const T& v)
{
    std::hash<T> h;
    s ^= h(v) + 0x9e3779b9 + (s << 6) + (s >> 2);
}

namespace std
{

template<>
struct hash<OptixProgramGroupEntryKey>
{
    size_t operator()(const OptixProgramGroupEntryKey& v) const
    {
        size_t s = 0;
        hash_combine(s, v.module);
        hash_combine(s, v.entryname);
        return s;
    }
};

template<>
struct hash<OptixProgramGroupDescKey>
{
    size_t operator()(const OptixProgramGroupDescKey& v) const
    {
        size_t s = 0;
        hash_combine(s, v.kind);
        hash_combine(s, v.flags);
        for(const auto& e: v.entryPoints)
        {
            hash_combine(s, e);
        }
        return s;
    }
};

}    // end namespace std

namespace atcg
{
class RayTracingPipeline::Impl
{
public:
    Impl() = default;

    Impl(const atcg::ref_ptr<RaytracingContext>& context, const uint32_t num_rays);

    ~Impl();

    atcg::ref_ptr<RaytracingContext> context;
    OptixModuleCompileOptions module_compile_options     = {};
    OptixPipelineCompileOptions pipeline_compile_options = {};
    OptixPipelineLinkOptions pipeline_link_options       = {};
    OptixProgramGroupOptions program_group_options       = {};

    std::vector<char> readFile(const char* filename);
    std::string resolvePTXPath(const std::string& ptx_name);
    OptixModule createNewModule(const std::string& ptx_filename);
    OptixModule getCachedModule(const std::string& ptx_filename);
    OptixProgramGroup createNewProgramGroup(const OptixProgramGroupDesc& prog_group_desc);
    OptixProgramGroup getCachedProgramGroup(const OptixProgramGroupDesc& prog_group_desc);

    std::unordered_map<std::string, OptixModule> module_cache;
    std::unordered_map<OptixProgramGroupDescKey, OptixProgramGroup> program_groups;
    std::unordered_map<std::string, std::vector<OptixProgramGroup>> ray_program_groups;

    OptixPipeline pipeline;
    bool pipeline_created = false;
    uint32_t num_rays     = 1;
};

RayTracingPipeline::Impl::Impl(const atcg::ref_ptr<RaytracingContext>& context, const uint32_t num_rays)
{
    this->context  = context;
    this->num_rays = num_rays;

    module_compile_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    module_compile_options.optLevel         = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    module_compile_options.debugLevel       = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    pipeline_compile_options.usesMotionBlur                   = false;
    pipeline_compile_options.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pipeline_compile_options.numPayloadValues                 = 3;
    pipeline_compile_options.numAttributeValues               = 2;
    pipeline_compile_options.exceptionFlags                   = OPTIX_EXCEPTION_FLAG_NONE;
    pipeline_compile_options.pipelineLaunchParamsVariableName = "params";

    pipeline_link_options.maxTraceDepth = 1;
#if OPTIX_VERSION < 70700
    pipeline_link_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
#endif
}

RayTracingPipeline::Impl::~Impl()
{
    if(pipeline_created) optixPipelineDestroy(pipeline);

    for(const auto& [key, prog_group]: program_groups)
    {
        optixProgramGroupDestroy(prog_group);
    }

    for(const auto& [filename, module]: module_cache)
    {
        optixModuleDestroy(module);
    }
}

std::vector<char> RayTracingPipeline::Impl::readFile(const char* filename)
{
    std::ifstream input(filename, std::ios::binary);

    if(!input.is_open())
    {
        throw std::runtime_error("readFile: Could not open file! " + std::string(filename));
    }

    input.seekg(0, std::ios::end);
    size_t size = static_cast<size_t>(input.tellg());
    input.seekg(0, std::ios::beg);

    std::vector<char> buffer(size);
    input.read(buffer.data(), buffer.size());

    return buffer;
}

std::string RayTracingPipeline::Impl::resolvePTXPath(const std::string& ptx_name)
{
    namespace fs = std::filesystem;

    const fs::path requested(ptx_name);
    const fs::path ptx_dir = atcg::ptx_directory();
    std::vector<fs::path> candidates;

    if(requested.is_absolute())
    {
        // Absolute paths are used as-is
        candidates.push_back(requested);
    }
    else if(!requested.has_parent_path() && !requested.has_extension())
    {
        // Canonical form: bare module name, e.g. "PBRBSDF_ptx"
        candidates.push_back(ptx_dir / (ptx_name + ".ptx"));
    }
    else
    {
        // Legacy form: path relative to the working directory, e.g. "./bin/PBRBSDF_ptx.ptx"

        ATCG_WARN("PTX module given as path '{0}'. Paths relative to the working directory are deprecated; pass "
                  "the module name '{1}' instead.",
                  ptx_name,
                  requested.stem().string());


        candidates.push_back(requested);
        candidates.push_back(ptx_dir / requested.filename());
    }

    std::error_code ec;
    for(const auto& candidate: candidates)
    {
        if(fs::is_regular_file(candidate, ec))
        {
            return fs::absolute(candidate, ec).generic_string();
        }
    }

    std::string tried;
    for(const auto& candidate: candidates)
    {
        tried += "\n  " + candidate.generic_string();
    }
    std::string message = "Could not find PTX module '" + ptx_name + "'. Tried:" + tried +
                          "\nSet the environment variable ATCG_PTX_DIR to override the PTX directory.";
    ATCG_ERROR(message);
    throw std::runtime_error(message);
}

OptixModule RayTracingPipeline::Impl::createNewModule(const std::string& ptx_filename)
{
    char log[2048];
    size_t sizeof_log = sizeof(log);

    if(ptx_filename.empty())
    {
        return nullptr;
    }

    OptixModule ptx_module;

#if OPTIX_VERSION < 70700
    #define optixModuleCreate optixModuleCreateFromPTX
#endif

    std::vector<char> ptxSource = readFile(ptx_filename.c_str());
    OPTIX_CHECK(optixModuleCreate(context->getContextHandle(),
                                  &module_compile_options,
                                  &pipeline_compile_options,
                                  ptxSource.data(),
                                  ptxSource.size(),
                                  log,
                                  &sizeof_log,
                                  &ptx_module));
    if(sizeof_log > 1) ATCG_TRACE(log);

#if OPTIX_VERSION < 70700
    #undef optixModuleCreate
#endif

    return ptx_module;
}

OptixModule RayTracingPipeline::Impl::getCachedModule(const std::string& ptx_filename)
{
    // An empty name means "no program" (e.g. an unused any-hit shader)
    if(ptx_filename.empty())
    {
        return nullptr;
    }

    const std::string resolved_path = resolvePTXPath(ptx_filename);

    OptixModule& ptx_module = module_cache[resolved_path];
    if(ptx_module == nullptr)
    {
        ptx_module = createNewModule(resolved_path);
    }
    return ptx_module;
}

OptixProgramGroup RayTracingPipeline::Impl::createNewProgramGroup(const OptixProgramGroupDesc& prog_group_desc)
{
    char log[2048];
    size_t sizeof_log = sizeof(log);

    OptixProgramGroup prog_group;
    OPTIX_CHECK(optixProgramGroupCreate(context->getContextHandle(),
                                        &prog_group_desc,
                                        1,    // num program groups
                                        &program_group_options,
                                        log,
                                        &sizeof_log,
                                        &prog_group));
    if(sizeof_log > 1) ATCG_TRACE(log);
    return prog_group;
}

OptixProgramGroup RayTracingPipeline::Impl::getCachedProgramGroup(const OptixProgramGroupDesc& prog_group_desc)
{
    OptixProgramGroup& prog_group = program_groups[prog_group_desc];
    if(prog_group == nullptr)
    {
        prog_group = createNewProgramGroup(prog_group_desc);
    }
    return prog_group;
}

RayTracingPipeline::RayTracingPipeline(const atcg::ref_ptr<RaytracingContext>& context, const uint32_t num_rays)
{
    impl = std::make_unique<Impl>(context, num_rays);
}

RayTracingPipeline::~RayTracingPipeline() {}

OptixProgramGroup RayTracingPipeline::addRaygenShader(const ShaderEntryPointDesc& raygen_shader_desc)
{
    OptixModule ptx_module = impl->getCachedModule(raygen_shader_desc.ptx_filename);

    OptixProgramGroupDesc prog_group_desc    = {};
    prog_group_desc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    prog_group_desc.raygen.module            = ptx_module;
    prog_group_desc.raygen.entryFunctionName = raygen_shader_desc.entrypoint_name.c_str();

    return impl->getCachedProgramGroup(prog_group_desc);
}

OptixProgramGroup RayTracingPipeline::addCallableShader(const ShaderEntryPointDesc& callable_shader_desc)
{
    OptixModule ptx_module = impl->getCachedModule(callable_shader_desc.ptx_filename);

    // TODO directs VS continuation callable!!!

    OptixProgramGroupDesc prog_group_desc = {};
    prog_group_desc.kind                  = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;

    if(callable_shader_desc.entrypoint_name.rfind("__direct_callable__", 0) == 0)
    {
        prog_group_desc.callables.moduleDC            = ptx_module;
        prog_group_desc.callables.entryFunctionNameDC = callable_shader_desc.entrypoint_name.c_str();
    }
    else if(callable_shader_desc.entrypoint_name.rfind("__continuation_callable__", 0) == 0)
    {
        prog_group_desc.callables.moduleCC            = ptx_module;
        prog_group_desc.callables.entryFunctionNameCC = callable_shader_desc.entrypoint_name.c_str();
    }
    else
    {
        std::stringstream ss;
        ss << "Not a callable program entry point: " << callable_shader_desc.entrypoint_name;
        std::string ss_string = ss.str();
        ATCG_ERROR(ss_string);
        throw std::runtime_error(ss_string);
    }

    return impl->getCachedProgramGroup(prog_group_desc);
}

OptixProgramGroup RayTracingPipeline::addMissShader(const ShaderEntryPointDesc& miss_shader_desc)
{
    OptixModule ptx_module = impl->getCachedModule(miss_shader_desc.ptx_filename);

    OptixProgramGroupDesc prog_group_desc  = {};
    prog_group_desc.kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
    prog_group_desc.miss.module            = ptx_module;
    prog_group_desc.miss.entryFunctionName = miss_shader_desc.entrypoint_name.c_str();

    return impl->getCachedProgramGroup(prog_group_desc);
}

OptixProgramGroup RayTracingPipeline::addTrianglesHitGroupShader(const std::string& shape_type,
                                                                 const uint32_t shader_slot,
                                                                 const ShaderEntryPointDesc& closestHit_shader_desc,
                                                                 const ShaderEntryPointDesc& anyHit_shader_desc)
{
    OptixModule ptx_module_ch = impl->getCachedModule(closestHit_shader_desc.ptx_filename);
    OptixModule ptx_module_ah = impl->getCachedModule(anyHit_shader_desc.ptx_filename);

    OptixProgramGroupDesc prog_group_desc = {};
    prog_group_desc.kind                  = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    prog_group_desc.hitgroup.moduleCH     = ptx_module_ch;
    prog_group_desc.hitgroup.entryFunctionNameCH =
        ptx_module_ch ? closestHit_shader_desc.entrypoint_name.c_str() : nullptr;
    prog_group_desc.hitgroup.moduleAH            = ptx_module_ah;
    prog_group_desc.hitgroup.entryFunctionNameAH = ptx_module_ah ? anyHit_shader_desc.entrypoint_name.c_str() : nullptr;

    OptixProgramGroup group = impl->getCachedProgramGroup(prog_group_desc);

    auto it = impl->ray_program_groups.find(shape_type);
    if(it == impl->ray_program_groups.end())
    {
        impl->ray_program_groups[shape_type] = std::vector<OptixProgramGroup>(impl->num_rays);
    }

    impl->ray_program_groups[shape_type][shader_slot] = group;

    return group;
}

void RayTracingPipeline::createPipeline()
{
    char log[2048];
    size_t sizeof_log = sizeof(log);

    // Collect all program groups in plain vector
    std::vector<OptixProgramGroup> program_groups;
    std::transform(impl->program_groups.begin(),
                   impl->program_groups.end(),
                   std::back_inserter(program_groups),
                   [](const auto& entry) { return entry.second; });

    OPTIX_CHECK(optixPipelineCreate(impl->context->getContextHandle(),
                                    &impl->pipeline_compile_options,
                                    &impl->pipeline_link_options,
                                    program_groups.data(),
                                    program_groups.size(),
                                    log,
                                    &sizeof_log,
                                    &impl->pipeline));
    if(sizeof_log > 1) ATCG_TRACE(log);

    impl->pipeline_created = true;
}

OptixPipeline RayTracingPipeline::getPipeline() const
{
    return impl->pipeline;
}

uint32_t RayTracingPipeline::numRays() const
{
    return impl->num_rays;
}

const std::vector<OptixProgramGroup>& RayTracingPipeline::getRayProgramGroups(const std::string& shape_type) const
{
    return impl->ray_program_groups[shape_type];
}

TraceParameters
RayTracingPipeline::getRay(const uint32_t ray_type_index, const uint32_t miss_index, bool occlusion) const
{
    TraceParameters trace_params;

    trace_params.rayFlags =
        occlusion ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT : OPTIX_RAY_FLAG_NONE;
    trace_params.SBToffset    = ray_type_index;
    trace_params.SBTstride    = impl->num_rays;
    trace_params.missSBTIndex = miss_index;

    return trace_params;
}

void RayTracingPipeline::launch(CUdeviceptr params,
                                size_t params_size,
                                const OptixShaderBindingTable* sbt,
                                size_t width,
                                size_t height,
                                size_t depth,
                                CUstream stream,
                                bool synchronize) const
{
    OPTIX_CHECK(optixLaunch(getPipeline(), stream, params, params_size, sbt, width, height, depth));

    if(synchronize)
    {
        CUDA_SAFE_CALL(cudaStreamSynchronize(nullptr));
    }
}

}    // namespace atcg