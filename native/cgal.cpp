// SPDX-License-Identifier: GPL-3.0-or-later
#include <CGAL/Algebraic_kernel_d_2.h>
#include <CGAL/Gmpq.h>
#include <CGAL/Gmpz.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Integer = CGAL::Gmpz;
using Rational = CGAL::Gmpq;
using Kernel = CGAL::Algebraic_kernel_d_2<Integer>;
using Polynomial = Kernel::Polynomial_2;
using Univariate = Kernel::Polynomial_1;
using Root = Kernel::Algebraic_real_2;
using Interval = std::pair<Rational, Rational>;
using Coefficients = std::array<Integer, 9>;

constexpr std::array<std::pair<int, int>, 9> monomials{{
    {0,0}, {1,0}, {0,1}, {2,0}, {1,1}, {0,2}, {2,1}, {1,2}, {2,2}
}};

Polynomial polynomial(const Coefficients& coefficients) {
    std::array<std::array<Integer, 3>, 3> groups{};
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        auto [x, y] = monomials[i];
        groups[y][x] = coefficients[i];
    }
    std::vector<Univariate> outer;
    for (const auto& group : groups) {
        outer.emplace_back(group.begin(), group.end());
    }
    return Polynomial(outer.begin(), outer.end());
}

Polynomial derivative(const Coefficients& coefficients, bool x_axis) {
    Coefficients result{};
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        auto [x, y] = monomials[i];
        int factor = x_axis ? x-- : y--;
        if (factor == 0) continue;
        auto term = std::find(monomials.begin(), monomials.end(), std::make_pair(x, y));
        result[term - monomials.begin()] = coefficients[i] * Integer(factor);
    }
    return polynomial(result);
}

Interval multiply(const Interval& a, const Interval& b) {
    std::array<Rational, 4> products{a.first*b.first, a.first*b.second,
                                    a.second*b.first, a.second*b.second};
    auto bounds = std::minmax_element(products.begin(), products.end());
    return {*bounds.first, *bounds.second};
}

Interval depth_interval(const Coefficients& depth, const Integer& denominator,
                        const Interval& x, const Interval& y) {
    std::array<Interval, 3> xs{Interval{1, 1}, x, multiply(x, x)};
    std::array<Interval, 3> ys{Interval{1, 1}, y, multiply(y, y)};
    Interval result{0, 0};
    for (std::size_t i = 0; i < depth.size(); ++i) {
        auto [xi, yi] = monomials[i];
        Rational coefficient(depth[i], denominator);
        auto term = multiply(multiply(xs[xi], ys[yi]), {coefficient, coefficient});
        result.first += term.first;
        result.second += term.second;
    }
    return result;
}

Interval evaluate_interval(const Polynomial& polynomial, const Interval& x, const Interval& y) {
    Interval outer{0, 0};
    for (int j = polynomial.degree(); j >= 0; --j) {
        Interval inner{0, 0};
        for (int i = polynomial[j].degree(); i >= 0; --i) {
            inner = multiply(inner, x);
            inner.first += Rational(polynomial[j][i]);
            inner.second += Rational(polynomial[j][i]);
        }
        outer = multiply(outer, y);
        outer.first += inner.first;
        outer.second += inner.second;
    }
    return outer;
}

CGAL::Sign exact_sign(const Kernel& kernel, const Polynomial& polynomial, const Root& root) {
    if (CGAL::is_zero(polynomial)) return CGAL::ZERO;
    for (int precision = 32; precision <= 4096; precision *= 2) {
        auto x = kernel.approximate_absolute_x_2_object()(root, precision);
        auto y = kernel.approximate_absolute_y_2_object()(root, precision);
        auto bounds = evaluate_interval(polynomial, x, y);
        if (bounds.first > 0) return CGAL::POSITIVE;
        if (bounds.second < 0) return CGAL::NEGATIVE;
        if (precision == 32 && kernel.is_zero_at_2_object()(polynomial, root)) return CGAL::ZERO;
    }
    throw std::runtime_error("Polynomial sign did not resolve");
}

struct Admissible {
    Root root;
    CGAL::Sign facing;
    Interval x, y, depth;
};

bool order_depths(const Kernel& kernel, std::vector<Admissible>& roots,
                  const Coefficients& depth, const Integer& denominator) {
    for (int precision : {48, 80, 128, 192, 256}) {
        for (auto& value : roots) {
            value.x = kernel.approximate_absolute_x_2_object()(value.root, precision);
            value.y = kernel.approximate_absolute_y_2_object()(value.root, precision);
            value.depth = depth_interval(depth, denominator, value.x, value.y);
        }
        std::stable_sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) {
            return a.depth.first < b.depth.first;
        });
        if (std::adjacent_find(roots.begin(), roots.end(), [](const auto& a, const auto& b) {
                return a.depth.second >= b.depth.first;
            }) == roots.end()
            && std::all_of(roots.begin(), roots.end(), [](const auto& a) {
                return a.depth.first > 0 && a.depth.second - a.depth.first < Rational(Integer(1), Integer("10000000000"));
            })) {
            return true;
        }
    }
    return false;
}

void solve(Kernel& kernel, bool triangle, const Coefficients& f_coefficients,
           const Coefficients& g_coefficients, const Coefficients& depth,
           const Integer& denominator) {
    auto begin = std::chrono::steady_clock::now();
    auto f = polynomial(f_coefficients);
    auto g = polynomial(g_coefficients);
    if ((!CGAL::is_zero(f) && CGAL::total_degree(f) == 0)
        || (!CGAL::is_zero(g) && CGAL::total_degree(g) == 0)) {
        std::cout << "resolved 0 0 0\n";
        return;
    }
    if (CGAL::is_zero(f) || CGAL::is_zero(g) || !kernel.is_coprime_2_object()(f, g)) {
        std::cout << "unsupported 0 0 0\n";
        return;
    }
    f = kernel.make_square_free_2_object()(f);
    g = kernel.make_square_free_2_object()(g);
    auto kernel_begin = std::chrono::steady_clock::now();
    std::vector<std::pair<Root, int>> isolated;
    kernel.solve_2_object()(f, g, std::back_inserter(isolated));
    auto kernel_end = std::chrono::steady_clock::now();

    auto x = polynomial({0, 1});
    auto y = polynomial({0, 0, 1});
    auto one = polynomial({1});
    auto z = polynomial(depth);
    auto determinant = derivative(f_coefficients, true) * derivative(g_coefficients, false)
                     - derivative(f_coefficients, false) * derivative(g_coefficients, true);
    std::vector<Admissible> roots;
    auto sign = [&](const Polynomial& value, const Root& root) { return exact_sign(kernel, value, root); };
    for (const auto& item : isolated) {
        const auto& root = item.first;
        bool inside = triangle
            ? sign(x, root) >= 0 && sign(y, root) >= 0 && sign(one - x - y, root) >= 0
            : sign(x + one, root) >= 0 && sign(one - x, root) >= 0
              && sign(y + one, root) >= 0 && sign(one - y, root) >= 0;
        if (inside && sign(z, root) > 0) {
            roots.push_back({root, sign(determinant, root), {}, {}, {}});
        }
    }
    bool ordered = order_depths(kernel, roots, depth, denominator);
    auto end = std::chrono::steady_clock::now();
    using Nanoseconds = std::chrono::nanoseconds;
    std::cout << (ordered ? "resolved " : "unresolved ") << roots.size() << ' '
              << std::chrono::duration_cast<Nanoseconds>(kernel_end-kernel_begin).count() << ' '
              << std::chrono::duration_cast<Nanoseconds>(end-begin).count() << '\n';
    for (const auto& entry : roots) {
        std::cout << static_cast<int>(entry.facing) << ' ' << entry.x.first << ' ' << entry.x.second
                  << ' ' << entry.y.first << ' ' << entry.y.second << ' ' << entry.depth.first
                  << ' ' << entry.depth.second << '\n';
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    int triangle;
    while (std::cin >> triangle) {
        Coefficients f{}, g{}, z{};
        Integer denominator;
        for (auto* coefficients : {&f, &g, &z}) {
            for (auto& c : *coefficients) std::cin >> c;
        }
        if (!(std::cin >> denominator) || denominator <= 0) return 1;
        try {
            // CGAL 5.6 caches analyses for the lifetime of the kernel.
            // An independent query can release its cache while keeping the worker alive.
            Kernel kernel;
            solve(kernel, triangle != 0, f, g, z, denominator);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            std::cout << "error 0 0 0\n";
        }
        std::cout << std::flush;
    }
}
