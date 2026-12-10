"""Compile the added output function without ROS; exercise actual patch code.

Small message/Eigen doubles isolate publication from hardware and the estimator.
The full patched package is compiled separately by the Humble image build.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / 'patches/elevator-output.patch'


def added_function():
    additions = '\n'.join(line[1:] for line in PATCH.read_text().splitlines()
                          if line.startswith('+') and not line.startswith('+++'))
    start = additions.index('void LIONode::publish_registered_cloud(')
    opening = additions.index('{', start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (additions[end] == '{') - (additions[end] == '}')
        end += 1
    return additions[start:end]


HARNESS = r'''
#include <cassert>
#include <cmath>
#include <memory>
#include <string>
#include <vector>
namespace Eigen {
struct Vector3d {
    double v[3];
    Vector3d(double x=0, double y=0, double z=0):v{x,y,z} {}
    double x()const{return v[0];} double y()const{return v[1];}
    double z()const{return v[2];} double& z(){return v[2];}
    Vector3d operator+(const Vector3d& b)const {
        return {x()+b.x(),y()+b.y(),z()+b.z()};
    }
};
struct Matrix3d {
    double a[3][3]={{1,0,0},{0,1,0},{0,0,1}};
    Vector3d operator*(const Vector3d& b)const {
        Vector3d out;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)out.v[i]+=a[i][j]*b.v[j];
        return out;
    }
    Matrix3d operator*(const Matrix3d& b)const {
        Matrix3d out;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            out.a[i][j]=0;
            for(int k=0;k<3;++k)out.a[i][j]+=a[i][k]*b.a[k][j];
        }
        return out;
    }
};
struct Quaterniond {
    Matrix3d r;
    Matrix3d toRotationMatrix()const{return r;}
    Vector3d operator*(const Vector3d& b)const{return r*b;}
};
}
struct Point {double x,y,z,intensity,curvature;};
struct PointCloudXYZI {
    using Ptr=std::shared_ptr<PointCloudXYZI>;
    std::vector<Point> points;
    bool empty()const{return points.empty();}
};
struct State {
    Eigen::Quaterniond q;
    Eigen::Vector3d p;
    bool in_elevator=false;
    double z=0;
};
namespace lio_ros {
struct PointCloud2 {
    struct Header {std::string frame_id; double stamp=0;} header;
    std::vector<Point> points;
};
}
namespace pcl {
void toROSMsg(const PointCloudXYZI& cloud,lio_ros::PointCloud2& msg){msg.points=cloud.points;}
}
struct Publisher {
    bool enabled=true;
    int calls=0;
    lio_ros::PointCloud2 last;
    explicit operator bool()const{return enabled;}
    void publish(const lio_ros::PointCloud2& m){++calls;last=m;}
};
Eigen::Matrix3d imu_R_lidar;
Eigen::Vector3d imu_t_lidar;
double get_ros_time(double stamp){return stamp;}
class LIONode {
public:
    Publisher registered_cloud_pub_;
    std::string world_frame_="louti_world";
    void publish_registered_cloud(const PointCloudXYZI::Ptr&,const State&,double);
};
// FUNCTION
bool close(double a,double b){return std::abs(a-b)<1e-10;}
int main(){
    LIONode node;
    State state;
    state.q.r={{{1,0,0},{0,0,-1},{0,1,0}}}; // world <- IMU roll 90 degrees
    state.p={10,20,30};
    imu_R_lidar={{{0,-1,0},{1,0,0},{0,0,1}}}; // IMU <- LiDAR yaw 90 degrees
    imu_t_lidar={.1,.2,.3};
    auto cloud=std::make_shared<PointCloudXYZI>();
    cloud->points.push_back({2,3,4,73,123});
    cloud->points.push_back({0,0,0,17,456});
    state.in_elevator=true; state.z=5;
    node.publish_registered_cloud(cloud,state,124.875);
    const auto elevated=node.registered_cloud_pub_.last;
    assert(elevated.header.frame_id=="louti_world");
    assert(elevated.header.stamp==124.875);
    assert(elevated.points.size()==2);
    assert(close(elevated.points[0].x,7.1));
    assert(close(elevated.points[0].y,15.7));
    assert(close(elevated.points[0].z,37.2));
    assert(close(elevated.points[1].x,10.1));
    assert(close(elevated.points[1].y,19.7));
    assert(close(elevated.points[1].z,35.2));
    assert(elevated.points[0].intensity==73 && elevated.points[0].curvature==123);
    // Publishing must not modify the input used by the estimator/map.
    assert(cloud->points[0].x==2 && cloud->points[0].y==3 && cloud->points[0].z==4);
    state.in_elevator=false;
    node.publish_registered_cloud(cloud,state,125.125);
    assert(close(node.registered_cloud_pub_.last.points[0].z,32.2));
    assert(node.registered_cloud_pub_.last.header.stamp==125.125);
    assert(node.registered_cloud_pub_.calls==2);
    node.registered_cloud_pub_.enabled=false;
    node.publish_registered_cloud(cloud,state,200);
    node.registered_cloud_pub_.enabled=true;
    node.publish_registered_cloud(nullptr,state,200);
    node.publish_registered_cloud(std::make_shared<PointCloudXYZI>(),state,200);
    assert(node.registered_cloud_pub_.calls==2);
}
'''


class ElevatorOutputPatchTests(unittest.TestCase):
    def test_same_update_source_stamp_and_output_only_scope(self):
        patch = PATCH.read_text()
        touched = [line[6:] for line in patch.splitlines() if line.startswith('+++ b/')]
        self.assertEqual(touched, ['include/support/LIONode.h', 'src/main.cpp', 'src/node/publish.cpp'])
        self.assertIn('+        const double source_stamp = lidar_end_time;', patch)
        self.assertIn('+        publish_imu_odometry(post_state, source_stamp);', patch)
        self.assertIn('+        publish_registered_cloud(result.dedistorted_cloud, post_state, source_stamp);', patch)
        self.assertNotIn('now()', added_function())
        self.assertNotIn('p_eskf_estimator', added_function())

    @unittest.skipUnless(shutil.which('g++'), 'C++ compiler required for isolated publication test')
    def test_actual_cpp_publication_geometry_stamp_and_no_input_mutation(self):
        with tempfile.TemporaryDirectory(prefix='louti-elevator-output-') as folder:
            folder = Path(folder)
            cpp = folder / 'publication.cpp'
            cpp.write_text(HARNESS.replace('// FUNCTION', added_function()))
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            str(cpp), '-o', str(folder / 'publication')], check=True,
                           capture_output=True, text=True)
            subprocess.run([str(folder / 'publication')], check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
