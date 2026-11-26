from pathlib import Path

p = Path(__file__).resolve().parent / "content_v2.js"
c = p.read_text(encoding="utf8")


def rep(a, b):
    global c
    assert a in c, "NOT FOUND: " + a[:70]
    c = c.replace(a, b, 1)


rep('  eq("newmark", "R = M ẍ_{i+1} + c ẋ_{i+1} + μMg tanh(ẋ_{i+1}/v_{ε}) + F_{s}(x_{i+1}) − F(t_{i+1}),    K_{eff} = M/(βΔt²) + c_{eff}γ/(βΔt) + K_{t}(x_{i+1})"),',
    '  eq("newmark", "R = M ẍ_{i+1} + c ẋ_{i+1} + μMg tanh(ẋ_{i+1}/v_{ε}) + F_{s}(x_{i+1}) − F(t_{i+1})"),\n  eq("newmark2", "K_{eff} = M/(βΔt²) + c_{eff} γ/(βΔt) + K_{t}(x_{i+1}),     Δx_{i+1} = −R/K_{eff}"),')
rep('"**Adaptive Runge–Kutta (RK45, Dormand–Prince) with event detection** (SciPy solve_ivp).',
    '"**Adaptive Runge–Kutta (RK45, Dormand and Prince, 1980) with event detection** (SciPy solve_ivp).')
rep('"**Newmark-β method** (average acceleration, γ = 1/2, β = 1/4), the standard implicit method of structural dynamics.',
    '"**Newmark-β method** (Newmark, 1959) with average acceleration (γ = 1/2, β = 1/4), the standard implicit method of structural dynamics (Chopra, 2012).')
rep('fig("fftds", "outputs/v2/fft_dataset/fft_dataset_summary.png", 6.4,', 'fig("fftds", "outputs/v2/fft_dataset/fft_dataset_summary.png", 5.5,')
rep('  "Cooley, J.W., Tukey, J.W., 1965.',
    '  "Chopra, A.K., 2012. Dynamics of Structures: Theory and Applications to Earthquake Engineering, 4th ed. Prentice Hall, Upper Saddle River, NJ.",\n  "Cooley, J.W., Tukey, J.W., 1965.')
rep('  "Erturk, A., Inman, D.J., 2011.',
    '  "Dormand, J.R., Prince, P.J., 1980. A family of embedded Runge–Kutta formulae. Journal of Computational and Applied Mathematics 6 (1), 19–26.",\n  "Erturk, A., Inman, D.J., 2011.')
rep('  "Paszke, A., et al., 2019.',
    '  "Newmark, N.M., 1959. A method of computation for structural dynamics. Journal of the Engineering Mechanics Division, ASCE 85 (EM3), 67–94.",\n  "Paszke, A., et al., 2019.')
p.write_text(c, encoding="utf8")
print("ok")
