#!/usr/bin/env python
# Created by "Thieu" at 09:42, 20/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from scipy import optimize
from enoppy.paper_based import ihaoavoa_2022


prob = ihaoavoa_2022.TensionCompressionSpringProblem()

# SLSQP expects nonnegative inequality residuals. ENOPPY uses g(x) <= 0.
result = optimize.minimize(
    lambda x: prob.get_objs(x)[0],
    x0=[0.06, 0.5, 8],
    method="SLSQP",
    bounds=prob.bounds,
    constraints={"type": "ineq", "fun": lambda x: -prob.get_cons(x)},
    options={"ftol": 1e-10},
)
if not result.success:
    raise RuntimeError(result.message)
print("Solution:", result.x)
print("Objective value:", result.fun)
print("Constraint residuals:", prob.get_cons(result.x))
