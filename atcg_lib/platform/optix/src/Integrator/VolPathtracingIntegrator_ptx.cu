#pragma cuda_source_property_format = PTX

#include <Core/CUDA.h>

#include <Integrator/VolPathtracingData.cuh>

#include <Core/TraceParameters.h>
#include <Core/SurfaceInteraction.h>
#include <Core/Payload.h>
#include <Math/Random.h>
#include <Integrator/MIS.h>

extern "C"
{
    __constant__ atcg::VolPathtracingParams params;
}

extern "C" __global__ void __raygen__rg()
{
    uint3 launch_idx = optixGetLaunchIndex();

    uint32_t pixel_index = launch_idx.x + params.image_width * launch_idx.y;
    uint64_t seed        = atcg::sampleTEA64(pixel_index, params.frame_counter);
    atcg::PCG32 rng(seed);

    atcg::CameraRay camera_ray = params.sensor->generateRay(glm::ivec2(launch_idx.x, launch_idx.y), rng);

    if(!camera_ray.valid)
    {
        return;
    }

    atcg::SampledSpectrum radiance(0);
    atcg::SampledWavelengths wavelengths = atcg::SampledWavelengths::sampleSpectrum(rng.nextFloat(), 380.0f, 780.0f);
    int32_t entity_id                    = -1;

    bool next_ray_valid = true;

    atcg::AnyInteraction last_ai;
    last_ai->pdf = 1.0f;

    float eta = 1.0f;

    for(int n = 0; n < params.max_depth; ++n)
    {
        if(!next_ray_valid) break;
        next_ray_valid = false;

        if(params.use_rr)
        {
            float rr_prob = glm::min(camera_ray.importance.maxComponent() / (eta * eta), 0.95f);
            if(rng.nextFloat() < rr_prob)
            {
                camera_ray.importance /= rr_prob;
            }
            else
            {
                next_ray_valid = false;
                break;
            }
        }

        atcg::SurfaceInteraction si;
        atcg::traceWithDataPointer<atcg::SurfaceInteraction>(params.handle,
                                                             camera_ray.ray.origin,
                                                             camera_ray.ray.direction,
                                                             0.00001f,
                                                             1e16f,
                                                             &si,
                                                             params.surface_trace_params);
        if(si.isValid() &&
           camera_ray.ray.current_medium)    // For now, we only allow media inside objects. So if si not valid, reject
        {
            float max_distance = glm::length(si.position - camera_ray.ray.origin);
            atcg::MediumSamplingResult result =
                camera_ray.ray.current_medium->sampleMediumEvent(camera_ray.ray.origin,
                                                                 camera_ray.ray.direction,
                                                                 max_distance,
                                                                 wavelengths,
                                                                 rng);

            radiance += camera_ray.importance * result.radiance_weight;
            camera_ray.importance *= result.transmittance_weight;

            // Check if a medium event was sampled. Otherwise, skip to surface rendering
            if(result.interaction.isValid())
            {
                atcg::MediumInteraction mi = result.interaction;

                // NEE
                do
                {
                    if(params.num_emitters == 0) break;

                    uint32_t emitter_index = rng.nextUint32() % params.num_emitters;

                    float emitter_selection_pdf = 1.0f / ((float)params.num_emitters);

                    const atcg::EmitterVPtrTable* emitter = params.emitters[emitter_index];

                    atcg::EmitterSamplingResult emitter_sampling = emitter->sampleLight(mi, wavelengths, rng);

                    if(emitter_sampling.pdf_dw == 0)
                    {
                        break;
                    }
                    emitter_sampling.pdf_dw *= emitter_selection_pdf;
                    emitter_sampling.radiance_weight_at_receiver /= emitter_selection_pdf;

                    atcg::SurfaceInteraction si_dummy;
                    atcg::traceWithDataPointer<atcg::SurfaceInteraction>(params.handle,
                                                                         mi.position,
                                                                         emitter_sampling.direction_to_light,
                                                                         0.0f,
                                                                         emitter_sampling.distance_to_light - 1e-3f,
                                                                         &si_dummy,
                                                                         params.surface_trace_params);

                    float max_distance = emitter_sampling.distance_to_light;
                    if(si_dummy.isValid())
                    {
                        if(!si_dummy.bsdf || !si_dummy.bsdf->isNull()) break;

                        if(atcg::traceOcclusion(params.handle,
                                                si_dummy.position,
                                                emitter_sampling.direction_to_light,
                                                1e-3f,
                                                emitter_sampling.distance_to_light - si_dummy.incoming_distance -
                                                    1e-3f))
                        {
                            break;
                        }

                        max_distance = si_dummy.incoming_distance;
                    }

                    float transmittance_to_light =
                        camera_ray.ray.current_medium->evalTransmittance(mi.position,
                                                                         emitter_sampling.direction_to_light,
                                                                         max_distance,
                                                                         rng);

                    auto phase_result = camera_ray.ray.current_medium->phase_function->evalPhaseFunction(
                        mi,
                        emitter_sampling.direction_to_light);
                    float phase_pdf = phase_result.pdf_dw;
                    float sampling_pdf =
                        (int)(emitter->flags & atcg::EmitterFlags::InfinitesimalSize) != 0 ? 0.0f : phase_pdf;

                    float mis_weight = atcg::BalanceHeuristic::apply(emitter_sampling.pdf_dw, sampling_pdf);

                    radiance += mis_weight * camera_ray.importance * transmittance_to_light *
                                phase_result.phase_function_value * emitter_sampling.radiance_weight_at_receiver;
                } while(false);

                const atcg::PhaseFunctionVPtrTable* phase_function = camera_ray.ray.current_medium->phase_function;
                atcg::PhaseFunctionSamplingResult phase_result     = phase_function->samplePhaseFunction(mi, rng);
                if(phase_result.pdf_dw == 0)
                {
                    next_ray_valid = false;
                    last_ai->setInvalid();
                    break;
                }

                camera_ray.ray.origin    = mi.position;
                camera_ray.ray.direction = glm::normalize(phase_result.outgoing_ray_dir);
                camera_ray.importance *= phase_result.phase_function_weight;
                next_ray_valid = true;

                last_ai      = mi;
                last_ai->pdf = phase_result.pdf_dw;

                continue;
            }
        }

        if(!si.isValid())
        {
            if(params.environment_emitter && (!params.hide_emitters || n > 0))
            {
                bool mis_valid              = last_ai->isValid();
                float emitter_selection_pdf = 1.0f / ((float)params.num_emitters);
                float emitter_sampling_pdf =
                    mis_valid ? params.environment_emitter->evalLightSamplingPdf(last_ai, si) * emitter_selection_pdf
                              : 0.0f;
                float mis_weight = atcg::BalanceHeuristic::apply(last_ai->pdf, emitter_sampling_pdf);
                radiance += mis_weight * camera_ray.importance * params.environment_emitter->evalLight(si, wavelengths);
            }
            next_ray_valid = false;
            break;
        }

        if(n == 0)
        {
            entity_id = si.entity_id;
        }

        // Check for light source
        if(si.emitter && (!params.hide_emitters || n > 0))
        {
            bool mis_valid              = last_ai->isValid();
            float emitter_selection_pdf = 1.0f / ((float)params.num_emitters);
            float emitter_sampling_pdf  = mis_valid ? si.emitter->evalLightSamplingPdf(last_ai, si) : 0.0f;
            float mis_weight =
                atcg::BalanceHeuristic::apply(last_ai->pdf, emitter_sampling_pdf * emitter_selection_pdf);
            radiance += mis_weight * camera_ray.importance * si.emitter->evalLight(si, wavelengths);
        }

        // PBR Sampling
        if(si.bsdf)
        {
            // Next-event estimation
            do
            {
                // Null surfaces (medium boundaries) do not contribute to NEE
                if(si.bsdf->isNull()) break;

                if(params.num_emitters == 0) break;

                uint32_t emitter_index = rng.nextUint32() % params.num_emitters;

                float emitter_selection_pdf = 1.0f / ((float)params.num_emitters);

                const atcg::EmitterVPtrTable* emitter = params.emitters[emitter_index];

                if(si.emitter == emitter) break;

                atcg::EmitterSamplingResult emitter_sampling = emitter->sampleLight(si, wavelengths, rng);

                if(emitter_sampling.pdf_dw == 0) break;

                emitter_sampling.pdf_dw *= emitter_selection_pdf;
                emitter_sampling.radiance_weight_at_receiver /= emitter_selection_pdf;

                // Determine the medium the shadow ray starts in. If the light is on the same side as the incoming
                // ray (reflection), it is the medium the path currently travels in. Otherwise (transmission), it is
                // the medium on the other side of the surface.
                float cos_theta_in    = glm::dot(si.normal, si.incoming_direction);
                float cos_theta_light = glm::dot(si.normal, emitter_sampling.direction_to_light);
                const atcg::MediumVPtrTable* start_medium =
                    cos_theta_in * cos_theta_light < 0 ? camera_ray.ray.current_medium
                                                       : (cos_theta_light < 0 ? si.inside_medium : si.outside_medium);

                // Only a single null boundary between the surface and the light is supported
                atcg::SurfaceInteraction si_dummy;
                atcg::traceWithDataPointer<atcg::SurfaceInteraction>(params.handle,
                                                                     si.position,
                                                                     emitter_sampling.direction_to_light,
                                                                     1e-3f,
                                                                     emitter_sampling.distance_to_light - 1e-3f,
                                                                     &si_dummy,
                                                                     params.surface_trace_params);

                float transmittance_to_light = 1.0f;
                if(si_dummy.isValid())
                {
                    if(!si_dummy.bsdf || !si_dummy.bsdf->isNull()) break;

                    float remaining_distance = emitter_sampling.distance_to_light - si_dummy.incoming_distance;

                    if(atcg::traceOcclusion(params.handle,
                                            si_dummy.position,
                                            emitter_sampling.direction_to_light,
                                            1e-3f,
                                            remaining_distance - 1e-3f))
                    {
                        break;
                    }

                    if(start_medium)
                    {
                        transmittance_to_light *= start_medium->evalTransmittance(si.position,
                                                                                  emitter_sampling.direction_to_light,
                                                                                  si_dummy.incoming_distance,
                                                                                  rng);
                    }

                    // Medium behind the null boundary
                    const atcg::MediumVPtrTable* next_medium =
                        glm::dot(si_dummy.normal, emitter_sampling.direction_to_light) < 0 ? si_dummy.inside_medium
                                                                                           : si_dummy.outside_medium;
                    if(next_medium)
                    {
                        transmittance_to_light *= next_medium->evalTransmittance(si_dummy.position,
                                                                                 emitter_sampling.direction_to_light,
                                                                                 remaining_distance,
                                                                                 rng);
                    }
                }
                else if(start_medium)
                {
                    transmittance_to_light *= start_medium->evalTransmittance(si.position,
                                                                              emitter_sampling.direction_to_light,
                                                                              emitter_sampling.distance_to_light,
                                                                              rng);
                }

                if(transmittance_to_light == 0.0f) break;

                atcg::BSDFEvalResult bsdf_result =
                    si.bsdf->evalBSDF(si, emitter_sampling.direction_to_light, wavelengths);

                float bsdf_pdf   = (int)(emitter->flags & atcg::EmitterFlags::InfinitesimalSize) != 0 ||
                                           (int)(bsdf_result.flags & atcg::BSDFComponentType::AnyDelta) != 0
                                       ? 0.0f
                                       : bsdf_result.pdf_dw;
                float mis_weight = atcg::BalanceHeuristic::apply(emitter_sampling.pdf_dw, bsdf_pdf);

                radiance += mis_weight * camera_ray.importance * transmittance_to_light *
                            emitter_sampling.radiance_weight_at_receiver * bsdf_result.bsdf_value;
            } while(false);

            auto result = si.bsdf->sampleBSDF(si, wavelengths, rng);

            if(result.pdf_dw > 0.0f)
            {
                camera_ray.ray.origin    = si.position;
                camera_ray.ray.direction = result.out_dir;
                camera_ray.importance *= result.bsdf_weight;
                eta *= result.eta;
                next_ray_valid = true;

                if(!si.bsdf->isNull())
                {
                    // If the sampled component is a null transmission, we don't want to count it because for NEE we
                    // need the last non-null-transportation interaction. This is a bit hacky but it works for now.
                    last_ai      = si;
                    last_ai->pdf = result.pdf_dw;

                    if((int)(result.flags & atcg::BSDFComponentType::AnyDelta) != 0)
                    {
                        last_ai->setInvalid();    // Invalidate last_ai to prevent NEE for delta interactions
                    }
                }

                // Check if we are entering the geometry or leaving the geometry and assign si.inside_medium or
                // si.outside_medium, respectively.
                float cos_theta_curr_ray = glm::dot(si.normal, si.incoming_direction);
                float cos_theta_next_ray = glm::dot(si.normal, camera_ray.ray.direction);
                // Only change the medium if we have a transmission...
                if(cos_theta_curr_ray * cos_theta_next_ray > 0)
                {
                    camera_ray.ray.current_medium = cos_theta_next_ray < 0 ? si.inside_medium : si.outside_medium;
                }
            }
        }
    }

    params.sensor->addSample(glm::ivec3(launch_idx.x, launch_idx.y, params.frame_counter), radiance, wavelengths);

    if(params.entity_ids)
    {
        params.entity_ids[pixel_index] = entity_id;
    }
}

extern "C" __global__ void __miss__ms()
{
    atcg::SurfaceInteraction* si = getPayloadDataPointer<atcg::SurfaceInteraction>();
    float3 optix_world_dir       = optixGetWorldRayDirection();
    glm::vec3 ray_dir            = glm::make_vec3((float*)&optix_world_dir);

    si->setInvalid();
    si->incoming_direction = ray_dir;
}