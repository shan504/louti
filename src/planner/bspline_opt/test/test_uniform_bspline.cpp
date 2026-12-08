#include <gtest/gtest.h>

#include <Eigen/Core>
#include <bspline_opt/uniform_bspline.h>

TEST(UniformBspline, EvaluatesLinearControlPoints)
{
  Eigen::MatrixXd points = Eigen::MatrixXd::Zero(3, 6);
  for (int i = 0; i < points.cols(); ++i) points(0, i) = static_cast<double>(i);

  scan_planner::UniformBspline spline(points, 3, 1.0);
  EXPECT_NEAR(spline.evaluateDeBoorT(0.0).x(), 1.0, 1e-9);
  EXPECT_NEAR(spline.evaluateDeBoorT(2.0).x(), 3.0, 1e-9);
  EXPECT_NEAR(spline.evaluateDeBoorT(2.0).y(), 0.0, 1e-9);
}

TEST(UniformBspline, DerivativeMatchesLinearSlope)
{
  Eigen::MatrixXd points = Eigen::MatrixXd::Zero(3, 6);
  for (int i = 0; i < points.cols(); ++i) points(0, i) = static_cast<double>(i);

  auto derivative = scan_planner::UniformBspline(points, 3, 0.5).getDerivative();
  const Eigen::Vector3d velocity = derivative.evaluateDeBoorT(0.75);
  EXPECT_NEAR(velocity.x(), 2.0, 1e-9);
  EXPECT_NEAR(velocity.y(), 0.0, 1e-9);
  EXPECT_NEAR(velocity.z(), 0.0, 1e-9);
}

TEST(UniformBspline, FullKnotRetimingBoundsThreeDimensionalMotion)
{
  // Seven controls exercise the short-spline case where the legacy interior
  // knot stretching range was too small. Repeated boundary controls give
  // exactly zero boundary velocity and acceleration.
  Eigen::MatrixXd points(3, 7);
  for (int i = 0; i < 3; ++i) points.col(i) = Eigen::Vector3d(0.0, 0.0, 0.4);
  points.col(3) = Eigen::Vector3d(0.15, 0.05, 0.55);
  for (int i = 4; i < 7; ++i) points.col(i) = Eigen::Vector3d(0.3, 0.0, 0.7);
  scan_planner::UniformBspline original(points, 3, 0.05);
  auto retimed = original;
  const double old_duration = original.getTimeSum();
  double scale = 0.0;
  ASSERT_TRUE(retimed.retimeToLimits(0.2, 0.3, scale));
  ASSERT_GT(scale, 1.0);
  EXPECT_NEAR(retimed.getTimeSum(), old_duration * scale, 1e-10);
  EXPECT_NEAR(retimed.getInterval(), original.getInterval() * scale, 1e-10);
  EXPECT_TRUE(retimed.getControlPoint().isApprox(points, 0.0));
  auto velocity = retimed.getDerivative();
  auto acceleration = velocity.getDerivative();
  EXPECT_LE(velocity.getControlPoint().colwise().norm().maxCoeff(), 0.2 + 1e-12);
  EXPECT_LE(acceleration.getControlPoint().colwise().norm().maxCoeff(), 0.3 + 1e-12);
  for (int i = 0; i <= 100; ++i)
  {
    const double t = old_duration * static_cast<double>(i) / 100.0;
    EXPECT_TRUE(original.evaluateDeBoorT(t).isApprox(retimed.evaluateDeBoorT(t * scale), 1e-10));
    EXPECT_LE(velocity.evaluateDeBoorT(t * scale).norm(), 0.2 + 1e-10);
    EXPECT_LE(acceleration.evaluateDeBoorT(t * scale).norm(), 0.3 + 1e-10);
  }
  EXPECT_NEAR(velocity.evaluateDeBoorT(0.0).norm(), 0.0, 1e-10);
  EXPECT_NEAR(acceleration.evaluateDeBoorT(0.0).norm(), 0.0, 1e-10);
  EXPECT_NEAR(velocity.evaluateDeBoorT(retimed.getTimeSum()).norm(), 0.0, 1e-10);
  EXPECT_NEAR(acceleration.evaluateDeBoorT(retimed.getTimeSum()).norm(), 0.0, 1e-10);
}

TEST(UniformBspline, RetimingScalesNonzeroBoundaryDerivativesExplicitly)
{
  Eigen::MatrixXd points(3, 7);
  for (int i = 0; i < 7; ++i)
    points.col(i) = Eigen::Vector3d(0.1 * i, 0.05 * i * i, 0.08 * i);
  scan_planner::UniformBspline original(points, 3, 0.1);
  auto retimed = original;
  double scale = 0.0;
  ASSERT_TRUE(retimed.retimeToLimits(0.2, 0.3, scale));
  auto old_velocity = original.getDerivative();
  auto new_velocity = retimed.getDerivative();
  auto old_acceleration = old_velocity.getDerivative();
  auto new_acceleration = new_velocity.getDerivative();
  for (double phase : {0.0, 0.5, 1.0})
  {
    const double t = original.getTimeSum() * phase;
    EXPECT_TRUE((old_velocity.evaluateDeBoorT(t) / scale).isApprox(
        new_velocity.evaluateDeBoorT(t * scale), 1e-10));
    EXPECT_TRUE((old_acceleration.evaluateDeBoorT(t) / (scale * scale)).isApprox(
        new_acceleration.evaluateDeBoorT(t * scale), 1e-10));
  }
}

TEST(UniformBspline, RetimingRejectsInvalidLimitsWithoutChangingKnots)
{
  Eigen::MatrixXd points = Eigen::MatrixXd::Zero(3, 7);
  scan_planner::UniformBspline spline(points, 3, 0.1);
  const auto knots = spline.getKnot();
  double scale = 0.0;
  EXPECT_FALSE(spline.retimeToLimits(0.0, 0.3, scale));
  EXPECT_FALSE(spline.retimeToLimits(0.2, -1.0, scale));
  EXPECT_TRUE(spline.getKnot().isApprox(knots, 0.0));
}
