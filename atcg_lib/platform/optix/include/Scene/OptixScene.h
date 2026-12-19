#pragma once

#include <Core/API.h>
#include <Core/Platform.h>
#include <Shape/Shape.h>
#include <Shape/ShapeInstance.h>
#include <Shape/IAS.h>
#include <Emitter/EnvironmentEmitter.h>
#include <Sensor/Sensor.h>
#include <Medium/Medium.h>
#include <DataStructure/BoundingBox.h>

#include <Scene/Scene.h>

#include <limits>

namespace atcg
{

class SceneAdapter;

/**
 * @brief A class to model a scene with optix components
 */
class ATCG_API OptixScene : public Scene
{
public:
    /**
     * @brief Default constructor
     */
    OptixScene() : Scene() {};

    /**
     * @brief Get the shapes
     *
     * @return The shapes
     */
    ATCG_INLINE const std::vector<atcg::ref_ptr<ShapeInstance>>& getShapes() const { return _shapes; }

    /**
     * @brief Get the Environment Emitter VPtr
     *
     * @return The VPtr Tables
     */
    ATCG_INLINE const atcg::DeviceBuffer<const EmitterVPtrTable*>& getEmitterVPtrTables() const
    {
        return _emitter_vptr_tables;
    }

    /**
     * @brief Get the environment emitter
     *
     * @return The environment emitter
     */
    ATCG_INLINE const atcg::ref_ptr<EnvironmentEmitter>& getEnvironmentEmitter() const { return _environment_emitter; }

    /**
     * @brief Get the emitter
     *
     * @return The emitter
     */
    ATCG_INLINE const std::vector<atcg::ref_ptr<Emitter>>& getEmitter() const { return _emitter; }

    /**
     * @brief Get the IAS
     *
     * @return The IAS
     */
    ATCG_INLINE const atcg::ref_ptr<InstanceAccelerationStructure>& getIAS() const { return _ias; }

    /**
     * @brief Get the sensor
     *
     * @return The sensor
     */
    ATCG_INLINE const atcg::ref_ptr<Sensor>& getSensor() const { return _sensor; }

    /**
     * @brief Set the sensor
     *
     * @param sensor The sensor
     */
    ATCG_INLINE void setSensor(const atcg::ref_ptr<Sensor>& sensor) { _sensor = sensor; }

    /**
     * @brief Get the shape instance data
     *
     * @return The shape instance data
     */
    ATCG_INLINE const atcg::DeviceBuffer<const ShapeInstanceData*>& getShapeInstanceData() const
    {
        return _shape_instance_data;
    }

    /**
     * @brief Find the medium a point lies in.
     * A point is considered inside a medium if it lies inside the (oriented) bounding box of the shape enclosing the
     * medium. If multiple bounding boxes contain the point, the medium with the smallest bounding box (the innermost
     * medium) is returned.
     *
     * @param point The point in world space
     * @param exclude_entity_id The entity id of a shape that should not be considered (e.g. the shape the point
     * belongs to)
     *
     * @return The medium or nullptr if the point does not lie inside a medium
     */
    ATCG_INLINE atcg::ref_ptr<Medium>
    findEnclosingMedium(const glm::vec3& point, uint32_t exclude_entity_id = std::numeric_limits<uint32_t>::max()) const
    {
        atcg::ref_ptr<Medium> result = nullptr;
        float min_volume             = std::numeric_limits<float>::max();
        for(const auto& container: _medium_containers)
        {
            if(container.entity_id == exclude_entity_id) continue;

            glm::vec3 local_point = glm::vec3(container.inv_model * glm::vec4(point, 1.0f));
            if(!atcg::Utils::insideBoundingBox(local_point, container.local_aabb)) continue;

            if(container.volume < min_volume)
            {
                min_volume = container.volume;
                result     = container.medium;
            }
        }

        return result;
    }

private:
    friend class SceneAdapter;

    /**
     * @brief A shape that encloses a medium. Used to determine in which medium a point lies.
     */
    struct MediumContainer
    {
        uint32_t entity_id;              ///< The entity id of the shape inside the OptixScene
        atcg::ref_ptr<Medium> medium;    ///< The medium inside the shape
        atcg::BoundingBox local_aabb;    ///< The bounding box of the shape in object space
        glm::mat4 inv_model;             ///< The inverse model matrix of the shape
        float volume;                    ///< The world space volume of the (oriented) bounding box
    };

    std::vector<atcg::ref_ptr<ShapeInstance>> _shapes;

    atcg::DeviceBuffer<const ShapeInstanceData*> _shape_instance_data;

    atcg::DeviceBuffer<const EmitterVPtrTable*> _emitter_vptr_tables;
    atcg::ref_ptr<EnvironmentEmitter> _environment_emitter = nullptr;
    std::vector<atcg::ref_ptr<Emitter>> _emitter;
    atcg::ref_ptr<Sensor> _sensor;

    atcg::ref_ptr<InstanceAccelerationStructure> _ias;

    std::vector<MediumContainer> _medium_containers;
};
}    // namespace atcg