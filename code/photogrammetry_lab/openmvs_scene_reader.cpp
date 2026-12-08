// Expose the installed OpenMVS Interface SDK's decoded scene as audit tables.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/types.hpp>
#define _USE_OPENCV
#include <OpenMVS/MVS/Interface.h>

namespace {

void csv_string(std::ostream& out, const std::string& value) {
    out << '"';
    for (const char ch : value) {
        if (ch == '"')
            out << '"';
        out << ch;
    }
    out << '"';
}

void inspect(const std::string& filename, const std::string& output, bool list_neighbors) {
    MVS::Interface scene;
    uint32_t version = 0;
    if (!MVS::ARCHIVE::SerializeLoad(scene, filename, &version) || version == 0)
        throw std::runtime_error("Unable to read a versioned OpenMVS Interface archive.");
    if (!scene.verticesColor.empty() && scene.verticesColor.size() != scene.vertices.size())
        throw std::runtime_error("Inconsistent OpenMVS vertex colors.");

    std::ofstream meta(output + "/scene_metadata.csv");
    std::ofstream images(output + "/scene_images.csv");
    std::ofstream points(output + "/scene_points.csv");
    meta.exceptions(std::ios::failbit | std::ios::badbit);
    images.exceptions(std::ios::failbit | std::ios::badbit);
    points.exceptions(std::ios::failbit | std::ios::badbit);
    images << std::setprecision(17);
    points << std::setprecision(17);

    size_t camera_count = 0;
    size_t pose_count = 0;
    for (const auto& platform : scene.platforms) {
        camera_count += platform.cameras.size();
        pose_count += platform.poses.size();
    }
    double transform_error = 0.;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const double difference = std::abs(scene.transform(i, j) - (i == j ? 1. : 0.));
            if (!std::isfinite(difference))
                throw std::runtime_error("Nonfinite scene transform.");
            transform_error = std::max(transform_error, difference);
        }
    meta << "archive_version,platforms,cameras,poses,images,points,colors,"
            "coordinate_bytes,camera_scalar_bytes,transform_max_abs_from_identity\n";
    meta << std::setprecision(17) << version << ',' << scene.platforms.size() << ',' << camera_count
         << ',' << pose_count << ',' << scene.images.size() << ',' << scene.vertices.size() << ','
         << scene.verticesColor.size() << ',' << sizeof(MVS::Interface::Pos3f::value_type) << ','
         << sizeof(MVS::Interface::Mat33d::value_type) << ',' << transform_error << '\n';

    images << "mvs_index,mvs_image_id,mvs_platform_id,mvs_camera_id,mvs_pose_id,"
              "path,mask_path,model,width,height,serialized_neighbors";
    for (const char prefix : {'k', 'r'})
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                images << ',' << prefix << i << j;
    images << ",center_x,center_y,center_z\n";
    for (size_t i = 0; i < scene.images.size(); ++i) {
        const auto& image = scene.images[i];
        const auto& platform = scene.platforms.at(image.platformID);
        const auto& camera = platform.cameras.at(image.cameraID);
        platform.poses.at(image.poseID);
        const auto pose = scene.GetPose(static_cast<uint32_t>(i));
        images << i << ',' << image.ID << ',' << image.platformID << ',' << image.cameraID
               << ',' << image.poseID << ',';
        csv_string(images, image.name);
        images << ',';
        csv_string(images, image.maskName);
        images << ',';
        csv_string(images, camera.name);
        images << ',' << camera.width << ',' << camera.height << ',' << image.viewScores.size();
        for (const auto* matrix : {&camera.K, &pose.R})
            for (const double value : matrix->val)
                images << ',' << value;
        images << ',' << pose.C.x << ',' << pose.C.y << ',' << pose.C.z << '\n';
    }

    points << "point_id,x_m,y_m,z_m,red,green,blue,views\n";
    for (size_t i = 0; i < scene.vertices.size(); ++i) {
        const auto& point = scene.vertices[i];
        points << i << ',' << point.X.x << ',' << point.X.y << ',' << point.X.z << ',';
        if (scene.verticesColor.empty()) {
            points << ",,,";
        } else {
            const auto& color = scene.verticesColor[i].c;
            points << static_cast<unsigned>(color.z) << ',' << static_cast<unsigned>(color.y) << ','
                   << static_cast<unsigned>(color.x) << ',';
        }
        for (size_t j = 0; j < point.views.size(); ++j) {
            const uint32_t view = point.views[j].imageID;
            if (view >= scene.images.size())
                throw std::runtime_error("Invalid OpenMVS view index.");
            if (j != 0)
                points << ' ';
            points << view;
        }
        points << '\n';
    }
    meta.close();
    images.close();
    points.close();

    if (list_neighbors) {
        std::ofstream neighbors(output + "/scene_neighbors.csv");
        neighbors.exceptions(std::ios::failbit | std::ios::badbit);
        neighbors << "reference_index,neighbor_index,shared_points,scale,angle_rad,area_fraction,score\n";
        neighbors << std::setprecision(17);
        for (size_t i = 0; i < scene.images.size(); ++i) {
            for (const auto& view : scene.images[i].viewScores) {
                if (view.ID >= scene.images.size() || view.ID == i)
                    throw std::runtime_error("Invalid OpenMVS neighbor index.");
                neighbors << i << ',' << view.ID << ',' << view.points << ',' << view.scale << ','
                          << view.angle << ',' << view.area << ',' << view.score << '\n';
            }
        }
        neighbors.close();
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3 && (argc != 4 || std::strcmp(argv[3], "--neighbors") != 0)) {
        std::cerr << "Usage: openmvs_scene_reader scene.mvs output_directory [--neighbors]\n";
        return 2;
    }
    try {
        inspect(argv[1], argv[2], argc == 4);
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
