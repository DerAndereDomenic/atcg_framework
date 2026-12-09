#pragma cuda_source_property_format = PTX

#include <Core/SurfaceInteraction.h>
#include <Shape/ShapeInstanceData.cuh>
#include <Shape/MeshShapeData.cuh>
#include <Core/Payload.h>
#include <DataStructure/Frame.h>

#include <optix.h>

extern "C" __global__ void __closesthit__mesh()
{
    atcg::SurfaceInteraction* si = getPayloadDataPointer<atcg::SurfaceInteraction>();
    const atcg::ShapeInstanceData* _sbt_data =
        *reinterpret_cast<const atcg::ShapeInstanceData**>(optixGetSbtDataPointer());
    const atcg::MeshShapeData sbt_data = *(atcg::MeshShapeData*)(_sbt_data->shape);

    float3 optix_world_dir = optixGetWorldRayDirection();
    glm::vec3 ray_dir      = glm::make_vec3((float*)&optix_world_dir);
    float tmax             = optixGetRayTmax();

    si->incoming_distance  = tmax;
    si->incoming_direction = ray_dir;
    si->primitive_idx      = optixGetPrimitiveIndex();
    float2 optix_barys     = optixGetTriangleBarycentrics();
    si->barys              = glm::make_vec2((float*)&optix_barys);

    glm::u32vec3 triangle_position_indices = sbt_data.faces_3d[si->primitive_idx];
    glm::u32vec3 triangle_uv_indices       = sbt_data.faces_uv[si->primitive_idx];
    glm::u32vec3 triangle_normal_indices   = sbt_data.faces_normals[si->primitive_idx];
    glm::u32vec3 triangle_color_indices    = sbt_data.faces_color[si->primitive_idx];
    glm::u32vec3 triangle_tangent_indices  = sbt_data.faces_tangents[si->primitive_idx];

    const glm::vec3 P0 = sbt_data.positions[triangle_position_indices.x];
    const glm::vec3 P1 = sbt_data.positions[triangle_position_indices.y];
    const glm::vec3 P2 = sbt_data.positions[triangle_position_indices.z];
    si->position       = (1.0f - si->barys.x - si->barys.y) * P0 + si->barys.x * P1 + si->barys.y * P2;
    // Transform local position to world position
    float3 optix_pos =
        optixTransformPointFromObjectToWorldSpace(make_float3(si->position.x, si->position.y, si->position.z));
    si->position = glm::make_vec3((float*)&optix_pos);

    const glm::vec3 N0 = sbt_data.normals[triangle_normal_indices.x];
    const glm::vec3 N1 = sbt_data.normals[triangle_normal_indices.y];
    const glm::vec3 N2 = sbt_data.normals[triangle_normal_indices.z];
    glm::vec3 normal   = (1.0f - si->barys.x - si->barys.y) * N0 + si->barys.x * N1 + si->barys.y * N2;
    normal             = cuda2glm(optixTransformNormalFromObjectToWorldSpace(glm2cuda(normal)));

    float normal_length = glm::length(normal);
    si->normal          = normal / normal_length;

    const glm::vec3 UV0 = sbt_data.uvs[triangle_uv_indices.x];
    const glm::vec3 UV1 = sbt_data.uvs[triangle_uv_indices.y];
    const glm::vec3 UV2 = sbt_data.uvs[triangle_uv_indices.z];
    si->uv              = (1.0f - si->barys.x - si->barys.y) * UV0 + si->barys.x * UV1 + si->barys.y * UV2;

    const glm::vec3 C0 = sbt_data.colors[triangle_color_indices.x];
    const glm::vec3 C1 = sbt_data.colors[triangle_color_indices.y];
    const glm::vec3 C2 = sbt_data.colors[triangle_color_indices.z];
    si->color          = (1.0f - si->barys.x - si->barys.y) * C0 + si->barys.x * C1 + si->barys.y * C2;
    si->color *= _sbt_data->color;

    si->bsdf    = _sbt_data->bsdf;
    si->emitter = _sbt_data->emitter;

    si->entity_id      = _sbt_data->entity_id;
    si->inside_medium  = _sbt_data->inside_medium;
    si->outside_medium = _sbt_data->outside_medium;

    if(sbt_data.tangents)
    {
        // Tangents from uv parameterization
        const glm::vec3 T0 = sbt_data.tangents[triangle_tangent_indices.x];
        const glm::vec3 T1 = sbt_data.tangents[triangle_tangent_indices.y];
        const glm::vec3 T2 = sbt_data.tangents[triangle_tangent_indices.z];

        glm::vec3 tangent = (1.0f - si->barys.x - si->barys.y) * T0 + si->barys.x * T1 + si->barys.y * T2;

        tangent = cuda2glm(optixTransformNormalFromObjectToWorldSpace(glm2cuda(tangent)));

        // renormalize after interpolation
        tangent = glm::normalize(tangent - glm::dot(tangent, si->normal) * si->normal);

        glm::vec3 bitangent = glm::normalize(glm::cross(si->normal, tangent));

        si->dx_du = tangent;
        si->dx_dv = bitangent;
    }
    else
    {
        // Fallback
        atcg::Frame frame = atcg::Frame(si->normal);    // Create a local frame based on the surface normal
        si->dx_du         = frame.localX();
        si->dx_dv         = frame.localY();
    }

    // We need dn/du and dn/dv.
    // n = normalize(N), therefore
    // dn/du = dn/dN * dN/du = (I - n * n^T) / |N| * dN/du, and similarly for dn/dv.
    // N = N0 * (1 - b1 - b2) + N1 * b1 + N2 * b2
    // => dN/du = N0 * (-db1/du - db2/du) + N1 * db1/du + N2 * db2/du
    //          = (N1 - N0) * db1/du + (N2 - N0) * db2/du
    // db/du = db/dx * dx/du, where dx/du is the tangent vector
    // b = [P1 - P0, P2 - P0]^+ * (x - P0), so db/dx = [P1 - P0, P2 - P0]^+ = (dP/db)^+
    // So in total:
    // dn/du = (I - n * n^T) / |N| * [N1 - N0, N2 - N0] * (dP/db)^+ * dx/du

    glm::vec3 dP_db1 = cuda2glm(optixTransformVectorFromObjectToWorldSpace(glm2cuda(P1 - P0)));
    glm::vec3 dP_db2 = cuda2glm(optixTransformVectorFromObjectToWorldSpace(glm2cuda(P2 - P0)));
    glm::vec3 dN_db1 = cuda2glm(optixTransformNormalFromObjectToWorldSpace(glm2cuda(N1 - N0)));
    glm::vec3 dN_db2 = cuda2glm(optixTransformNormalFromObjectToWorldSpace(glm2cuda(N2 - N0)));

    glm::mat2x3 dP_db = glm::mat2x3(dP_db1, dP_db2);
    glm::mat2x3 dN_db = glm::mat2x3(dN_db1, dN_db2);

    glm::mat2 gram = glm::transpose(dP_db) * dP_db;
    float gram_det = glm::determinant(gram);
    si->dn_du      = glm::vec3(0.0f);
    si->dn_dv      = glm::vec3(0.0f);

    // Skip degenerate triangles (relative check, independent of the triangle size)
    if(gram_det > 1e-6f * gram[0][0] * gram[1][1] && normal_length > 1e-6f)
    {
        glm::mat3x2 db_dP = glm::inverse(gram) * glm::transpose(dP_db);
        // n = normalize(N) = N / |N|, so dN/dn = (I - n * n^T) / |N|.
        glm::mat3 dn_dN = (glm::mat3(1.0f) - glm::outerProduct(si->normal, si->normal)) / normal_length;

        si->dn_du = dn_dN * (dN_db * (db_dP * si->dx_du));
        si->dn_dv = dn_dN * (dN_db * (db_dP * si->dx_dv));
    }
}