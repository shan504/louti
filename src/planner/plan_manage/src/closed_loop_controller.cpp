#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Eigen>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <scan_planner_msgs/msg/bspline.hpp>
#include <std_msgs/msg/bool.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.hpp>

#include "bspline_opt/uniform_bspline.h"

namespace scan_planner
{
class ClosedLoopController : public rclcpp::Node
{
public:
  ClosedLoopController() : Node("closed_loop_controller")
  {
    time_forward_ = declare_parameter<double>("time_forward", 0.8);
    heading_error_threshold_ = declare_parameter<double>("heading_error_threshold", 0.8);
    kp_pos_ = declare_parameter<double>("kp_pos", 0.8);
    kp_yaw_ = declare_parameter<double>("kp_yaw", 1.5);
    max_vx_ = declare_parameter<double>("max_vx", 0.75);
    max_vy_ = declare_parameter<double>("max_vy", 0.35);
    max_vyaw_ = std::min(declare_parameter<double>("max_vyaw", 1.0), kMaxVYawLimit);
    finish_dist_ = declare_parameter<double>("finish_dist", 0.15);
    odom_timeout_sec_ = declare_parameter<double>("odom_timeout_sec", 0.30);
    trajectory_timeout_sec_ = declare_parameter<double>("trajectory_timeout_sec", 30.0);
    trajectory_grace_sec_ = declare_parameter<double>("trajectory_grace_sec", 3.0);
    trajectory_start_timeout_sec_ = declare_parameter<double>("trajectory_start_timeout_sec", 0.5);
    future_stamp_tolerance_sec_ = declare_parameter<double>("future_stamp_tolerance_sec", 0.10);
    max_control_gap_sec_ = declare_parameter<double>("max_control_gap_sec", 0.25);
    expected_odom_frame_ = declare_parameter<std::string>("expected_odom_frame", "");
    require_execution_enabled_ = declare_parameter<bool>("require_execution_enabled", false);
    execution_enabled_timeout_sec_ = declare_parameter<double>("execution_enabled_timeout_sec", 0.5);
    for (const double value : {max_vx_, max_vy_, max_vyaw_, finish_dist_,
                              heading_error_threshold_, odom_timeout_sec_,
                              trajectory_timeout_sec_, trajectory_start_timeout_sec_,
                              max_control_gap_sec_, execution_enabled_timeout_sec_})
      if (!std::isfinite(value) || value <= 0.0)
        throw std::invalid_argument("Controller limits and timeouts must be finite and positive");
    for (const double value : {time_forward_, kp_pos_, kp_yaw_, trajectory_grace_sec_,
                              future_stamp_tolerance_sec_})
      if (!std::isfinite(value) || value < 0.0)
        throw std::invalid_argument("Controller gains, lookahead and grace must be finite and nonnegative");

    bspline_sub_ = create_subscription<scan_planner_msgs::msg::Bspline>(
        "planning/bspline", 10,
        std::bind(&ClosedLoopController::bsplineCallback, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "body_pose", rclcpp::SensorDataQoS(),
        std::bind(&ClosedLoopController::odomCallback, this, std::placeholders::_1));
    execution_enabled_sub_ = create_subscription<std_msgs::msg::Bool>(
        "execution_enabled", 10,
        std::bind(&ClosedLoopController::executionEnabledCallback, this, std::placeholders::_1));
    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 20);
    execution_frozen_pub_ = create_publisher<std_msgs::msg::Bool>("planning/go2_execution_frozen", 10);
    cmd_timer_ = create_wall_timer(std::chrono::milliseconds(10),
                                   std::bind(&ClosedLoopController::cmdCallback, this));
    last_update_time_ = now();
    RCLCPP_INFO(get_logger(), "Closed-loop controller ready");
  }

private:
  static constexpr double kMaxVYawLimit = 1.0;

  static double normalizeAngle(double angle)
  {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
  }

  static Eigen::Vector2d clampNorm(const Eigen::Vector2d &value, double max_norm)
  {
    const double norm = value.norm();
    return (norm <= max_norm || norm < 1e-6) ? value : value / norm * max_norm;
  }

  double estimateDesiredYaw(double t_cur, const Eigen::Vector3d &pos_des) const
  {
    const double t_look = std::min(traj_duration_, t_cur + time_forward_);
    Eigen::Vector3d direction = traj_[0].evaluateDeBoorT(t_look) - pos_des;
    if (direction.head<2>().squaredNorm() < 1e-4)
      direction = traj_[1].evaluateDeBoorT(t_cur);
    return direction.head<2>().squaredNorm() < 1e-4
        ? odom_yaw_ : std::atan2(direction.y(), direction.x());
  }

  void publishStop(double yaw_rate = 0.0)
  {
    geometry_msgs::msg::Twist cmd;
    cmd.angular.z = std::clamp(yaw_rate, -max_vyaw_, max_vyaw_);
    cmd_vel_pub_->publish(cmd);
  }

  void publishExecutionFrozen(bool frozen)
  {
    std_msgs::msg::Bool msg;
    msg.data = frozen;
    execution_frozen_pub_->publish(msg);
  }

  using SteadyClock = std::chrono::steady_clock;

  static double elapsed(const SteadyClock::time_point &since)
  {
    return std::chrono::duration<double>(SteadyClock::now() - since).count();
  }

  void invalidateTrajectory(const char *reason)
  {
    if (receive_traj_)
      RCLCPP_WARN(get_logger(), "Controller stopped: %s; a new trajectory is required", reason);
    receive_traj_ = false;
    publishExecutionFrozen(!executionAllowed());
    publishStop();
  }

  bool executionAllowed() const
  {
    return !require_execution_enabled_ ||
        (execution_enabled_ && elapsed(execution_enabled_received_) <= execution_enabled_timeout_sec_);
  }

  void executionEnabledCallback(const std_msgs::msg::Bool::ConstSharedPtr msg)
  {
    const bool was_allowed = executionAllowed();
    execution_enabled_ = msg->data;
    execution_enabled_received_ = SteadyClock::now();
    if (require_execution_enabled_ && (!msg->data || !was_allowed))
    {
      // New arming epoch: any buffered/pre-arm path must be replanned.
      minimum_trajectory_stamp_ = now();
      invalidateTrajectory(msg->data ? "new execution epoch" : "execution disarmed");
    }
  }

  bool validStamp(const builtin_interfaces::msg::Time &stamp, double max_age,
                  rclcpp::Time &converted) const
  {
    if (stamp.sec < 0 || stamp.nanosec >= 1000000000u)
      return false;
    converted = rclcpp::Time(stamp, get_clock()->get_clock_type());
    const double age = (now() - converted).seconds();
    return converted.nanoseconds() > 0 && age >= -future_stamp_tolerance_sec_ && age <= max_age;
  }

  void bsplineCallback(const scan_planner_msgs::msg::Bspline::ConstSharedPtr msg)
  {
    if (!executionAllowed())
    {
      minimum_trajectory_stamp_ = now();
      invalidateTrajectory("execution disabled or heartbeat expired");
      return;
    }
    // The local planner publishes cubic, strictly increasing uniform knot vectors.
    // Validate before constructing/evaluating Eigen splines: malformed arrays can
    // otherwise index outside the vector or divide by zero in the derivatives.
    rclcpp::Time stamp(0, 0, get_clock()->get_clock_type());
    if (!validStamp(msg->start_time, trajectory_start_timeout_sec_, stamp) ||
        stamp <= last_trajectory_stamp_ ||
        (require_execution_enabled_ && stamp < minimum_trajectory_stamp_) || msg->order != 3 || msg->pos_pts.size() < 4 ||
        msg->knots.size() != msg->pos_pts.size() + static_cast<size_t>(msg->order) + 1)
    {
      invalidateTrajectory("invalid, stale or out-of-order B-spline");
      return;
    }
    Eigen::MatrixXd points(3, msg->pos_pts.size());
    for (size_t i = 0; i < msg->pos_pts.size(); ++i)
      points.col(i) << msg->pos_pts[i].x, msg->pos_pts[i].y, msg->pos_pts[i].z;
    if (!points.allFinite())
    {
      invalidateTrajectory("non-finite B-spline control point");
      return;
    }
    Eigen::VectorXd knots(msg->knots.size());
    for (size_t i = 0; i < msg->knots.size(); ++i)
    {
      knots(i) = msg->knots[i];
      if (!std::isfinite(knots(i)) || (i > 0 && knots(i) - knots(i - 1) <= 1e-6))
      {
        invalidateTrajectory("invalid B-spline knot interval");
        return;
      }
    }
    UniformBspline position(points, msg->order, 0.1);
    position.setKnot(knots);
    auto velocity = position.getDerivative();
    auto acceleration = velocity.getDerivative();
    const double duration = position.getTimeSum();
    if (!std::isfinite(duration) || duration <= 1e-6 ||
        !velocity.getControlPoint().allFinite() || !acceleration.getControlPoint().allFinite())
    {
      invalidateTrajectory("invalid B-spline duration or derivative");
      return;
    }
    // A valid stationary spline is an explicit hold/stop, not a position
    // correction to chase for its nominal duration. This also prevents tiny
    // interpolation round-off (e.g. 0.6 -> 0.6000000000000001) becoming motion.
    if ((points.colwise() - points.col(0)).isZero(1e-9))
    {
      last_trajectory_stamp_ = stamp;  // preserve the replay barrier after stop
      traj_id_ = msg->traj_id;
      receive_traj_ = false;
      publishExecutionFrozen(false);
      publishStop();
      return;
    }
    traj_ = {position, velocity, acceleration};
    traj_duration_ = duration;
    traj_id_ = msg->traj_id;
    last_trajectory_stamp_ = stamp;
    trajectory_received_ = SteadyClock::now();
    exec_time_ = 0.0;
    last_update_time_ = now();
    last_control_tick_ = SteadyClock::now();
    receive_traj_ = true;
    RCLCPP_DEBUG(get_logger(), "Received trajectory %lld, duration %.3fs",
                 static_cast<long long>(traj_id_), traj_duration_);
  }

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    rclcpp::Time stamp(0, 0, get_clock()->get_clock_type());
    const auto &p = msg->pose.pose.position;
    const auto &q = msg->pose.pose.orientation;
    Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
    if (!validStamp(msg->header.stamp, odom_timeout_sec_, stamp) ||
        (!expected_odom_frame_.empty() && msg->header.frame_id != expected_odom_frame_) ||
        !Eigen::Vector3d(p.x, p.y, p.z).allFinite() || !rotation.coeffs().allFinite() ||
        !std::isfinite(rotation.norm()) || rotation.norm() < 1e-6)
    {
      have_odom_ = false;
      invalidateTrajectory("invalid or stale odometry");
      return;
    }
    // Duplicate/reordered network samples do not refresh either freshness clock.
    if (stamp <= last_odom_stamp_)
      return;
    rotation.normalize();
    geometry_msgs::msg::Quaternion normalized;
    normalized.x = rotation.x(); normalized.y = rotation.y();
    normalized.z = rotation.z(); normalized.w = rotation.w();
    odom_pos_ << p.x, p.y, p.z;
    odom_yaw_ = tf2::getYaw(normalized);
    last_odom_stamp_ = stamp;
    odom_received_ = SteadyClock::now();
    have_odom_ = true;
  }

  void cmdCallback()
  {
    if (!executionAllowed())
    {
      minimum_trajectory_stamp_ = now();
      invalidateTrajectory("execution disabled or heartbeat expired");
      return;
    }
    if (!receive_traj_ || !have_odom_)
    {
      publishExecutionFrozen(false);
      publishStop();
      return;
    }
    const auto current_time = now();
    const double odom_age = (current_time - last_odom_stamp_).seconds();
    const double trajectory_lifetime = std::min(
        trajectory_timeout_sec_, traj_duration_ + trajectory_grace_sec_);
    if (elapsed(odom_received_) > odom_timeout_sec_ || odom_age > odom_timeout_sec_ ||
        odom_age < -future_stamp_tolerance_sec_)
    {
      have_odom_ = false;
      invalidateTrajectory("odometry watchdog expired");
      return;
    }
    if (elapsed(trajectory_received_) > trajectory_lifetime)
    {
      invalidateTrajectory("trajectory watchdog expired");
      return;
    }
    const double dt = (current_time - last_update_time_).seconds();
    if (dt < 0.0 || dt > max_control_gap_sec_ || elapsed(last_control_tick_) > max_control_gap_sec_)
    {
      invalidateTrajectory("clock discontinuity or controller scheduling gap");
      return;
    }
    last_control_tick_ = SteadyClock::now();
    const double t_eval = std::min(exec_time_, traj_duration_);
    Eigen::Vector3d pos_des = traj_[0].evaluateDeBoorT(t_eval);
    const double desired_yaw = estimateDesiredYaw(t_eval, pos_des);
    if (!pos_des.allFinite() || !std::isfinite(desired_yaw))
    {
      invalidateTrajectory("non-finite spline evaluation");
      return;
    }
    const double yaw_error = normalizeAngle(desired_yaw - odom_yaw_);
    const double yaw_command = std::clamp(kp_yaw_ * yaw_error, -max_vyaw_, max_vyaw_);
    if (std::abs(yaw_error) > heading_error_threshold_)
    {
      publishExecutionFrozen(true);
      publishStop(yaw_command);
      last_update_time_ = current_time;
      return;
    }

    publishExecutionFrozen(false);
    exec_time_ = std::min(traj_duration_, exec_time_ + dt);
    last_update_time_ = current_time;
    pos_des = traj_[0].evaluateDeBoorT(exec_time_);
    const Eigen::Vector3d vel_des = traj_[1].evaluateDeBoorT(exec_time_);
    const Eigen::Vector2d pos_error(pos_des.x() - odom_pos_.x(), pos_des.y() - odom_pos_.y());
    const Eigen::Vector2d vel_world = clampNorm(
        Eigen::Vector2d(vel_des.x(), vel_des.y()) + kp_pos_ * pos_error,
        std::max(max_vx_, max_vy_));
    const double c = std::cos(odom_yaw_);
    const double s = std::sin(odom_yaw_);
    geometry_msgs::msg::Twist command;
    command.linear.x = std::clamp(c * vel_world.x() + s * vel_world.y(), -max_vx_, max_vx_);
    command.linear.y = std::clamp(-s * vel_world.x() + c * vel_world.y(), -max_vy_, max_vy_);
    command.angular.z = yaw_command;
    if (!std::isfinite(command.linear.x) || !std::isfinite(command.linear.y) ||
        !std::isfinite(command.angular.z))
    {
      invalidateTrajectory("non-finite velocity command");
      return;
    }
    if (exec_time_ >= traj_duration_ && (pos_des - odom_pos_).norm() < finish_dist_)
    {
      receive_traj_ = false;
      command = geometry_msgs::msg::Twist();
    }
    cmd_vel_pub_->publish(command);
  }

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr execution_frozen_pub_;
  rclcpp::Subscription<scan_planner_msgs::msg::Bspline>::SharedPtr bspline_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr execution_enabled_sub_;
  rclcpp::TimerBase::SharedPtr cmd_timer_;
  bool receive_traj_{false};
  bool have_odom_{false};
  std::vector<UniformBspline> traj_;
  double traj_duration_{0.0};
  std::int64_t traj_id_{0};
  Eigen::Vector3d odom_pos_{Eigen::Vector3d::Zero()};
  double odom_yaw_{0.0};
  double exec_time_{0.0};
  rclcpp::Time last_update_time_{0, 0, RCL_ROS_TIME};
  double time_forward_, heading_error_threshold_, kp_pos_, kp_yaw_;
  double max_vx_, max_vy_, max_vyaw_, finish_dist_;
  double odom_timeout_sec_, trajectory_timeout_sec_, trajectory_grace_sec_;
  double trajectory_start_timeout_sec_, future_stamp_tolerance_sec_, max_control_gap_sec_;
  std::string expected_odom_frame_;
  bool require_execution_enabled_{false}, execution_enabled_{false};
  double execution_enabled_timeout_sec_;
  SteadyClock::time_point execution_enabled_received_{SteadyClock::now()};
  rclcpp::Time minimum_trajectory_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_odom_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_trajectory_stamp_{0, 0, RCL_ROS_TIME};
  SteadyClock::time_point odom_received_{SteadyClock::now()};
  SteadyClock::time_point trajectory_received_{SteadyClock::now()};
  SteadyClock::time_point last_control_tick_{SteadyClock::now()};
};
}  // namespace scan_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<scan_planner::ClosedLoopController>());
  rclcpp::shutdown();
  return 0;
}
