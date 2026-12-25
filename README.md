# Interactive Bloch Sphere & Single-Qubit Gate Visualizer

An interactive quantum computing learning and visualization platform built with **Qiskit 2.x**, **Plotly**, and **Streamlit**. Every 3D Bloch sphere vector, trajectory arc, statevector amplitude, measurement probability, circuit equivalence check, and hardware basis decomposition is computed directly by Qiskit's quantum engine.

---

## 1. Project Overview

Understanding single-qubit quantum mechanics requires connecting abstract complex linear algebra ($|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$) to 3D geometric rotations on the Bloch sphere. This application bridges that gap by letting students and beginners build custom gate sequences, step through gate-by-gate state evolution, inspect intermediate trajectories, explore global vs. relative phase, verify gate identities, and observe hardware-level transpilation.

---

## 2. Problem Statement

Beginners learning quantum computing often struggle to:
- Visualize how unitary matrices (`X`, `Y`, `Z`, `H`, `S`, `T`, `Rx`, `Ry`, `Rz`, `U`) transform a qubit's state in 3D space.
- Understand why phase operations (`Z`, `S`, `T`, `Rz`) alter a quantum state without immediately changing computational-basis measurement probabilities.
- Distinguish unobservable **global phase** from physically observable **relative phase**.
- See how abstract gates map onto native hardware gates (`rz`, `sx`, `x`).

---

## 3. Project Objectives

1. Provide genuine, scientifically accurate single-qubit quantum simulation using Qiskit `Statevector` and `Operator`.
2. Render an interactive 3D Bloch sphere with poles, axes, state markers, and smooth Qiskit-computed trajectories.
3. Support step-by-step execution, forward/backward navigation, and a full state transition table.
4. Offer dedicated interactive labs for Landmark States, Individual Gates, Phase Interference, Circuit Equivalence, and Hardware Transpilation.
5. Present beginner-friendly explanations (*What happened?*, *Why did it happen?*, *What should I observe?*) alongside expandable mathematical details.

---

## 4. Quantum Computing Concepts Used

- **Qubits & Superposition:** Linear combinations of $|0\rangle$ and $|1\rangle$.
- **Statevectors & Born Rule:** Complex amplitudes $\alpha, \beta$ and measurement probabilities $P(0) = |\alpha|^2$, $P(1) = |\beta|^2$.
- **Bloch Sphere Geometry:** Mapping normalized pure states onto the unit sphere $S^2$.
- **Unitary Gates:** Pauli (`X`, `Y`, `Z`), Hadamard (`H`), Phase (`S`, `T`), continuous rotations (`Rx`, `Ry`, `Rz`), and universal `U(θ, φ, λ)`.
- **Global vs. Relative Phase:** Phase invariance vs. interference revealed by Hadamard.
- **State Fidelity & Gate Equivalence:** Distinguishing exact statevector equality from equivalence up to global phase.
- **Hardware Transpilation:** Compiling arbitrary single-qubit circuits to native basis gates (`rz`, `sx`, `x`).

---

## 5. Mathematical Formulas

- **Single-Qubit Pure State:**
  $$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle, \quad |\alpha|^2 + |\beta|^2 = 1$$
- **Bloch Cartesian Coordinates:**
  $$x = 2\operatorname{Re}(\alpha^*\beta), \quad y = 2\operatorname{Im}(\alpha^*\beta), \quad z = |\alpha|^2 - |\beta|^2$$
- **Spherical Representation:**
  $$|\psi\rangle = \cos(\theta/2)|0\rangle + e^{i\phi}\sin(\theta/2)|1\rangle$$
- **Measurement Probabilities:**
  $$P(0) = |\alpha|^2, \quad P(1) = |\beta|^2$$

---

## 6. Technology Stack

- **Python:** 3.11+
- **Quantum Engine:** Qiskit SDK 2.x (`QuantumCircuit`, `Statevector`, `Operator`, `transpile`, `state_fidelity`)
- **Numerical Computing:** NumPy
- **3D & 2D Visualization:** Plotly
- **Web Interface:** Streamlit
- **Testing:** Pytest

---

## 7. Project Architecture

The codebase separates quantum computation, visualization, and UI presentation into three independent layers:
- **`quantum/`**: Pure Qiskit & NumPy logic (`circuit_builder.py`, `state_analyzer.py`, `bloch_math.py`, `gate_comparator.py`, `transpiler.py`).
- **`visualization/`**: Plotly 3D Bloch sphere (`bloch_renderer.py`), smooth trajectory arcs (`trajectory_renderer.py`), and probability/amplitude/phase charts (`charts.py`).
- **`components/`**: Reusable Streamlit UI cards, controls, sidebar navigation, and transition tables.
- **`app.py`**: Main Streamlit application routing across all 7 pages.

---

## 8. Folder Structure

```text
Bloch_Sphere_Visualizer/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── quantum/
│   ├── __init__.py
│   ├── circuit_builder.py
│   ├── state_analyzer.py
│   ├── bloch_math.py
│   ├── gate_comparator.py
│   └── transpiler.py
│
├── visualization/
│   ├── __init__.py
│   ├── bloch_renderer.py
│   ├── trajectory_renderer.py
│   └── charts.py
│
├── components/
│   ├── __init__.py
│   ├── sidebar.py
│   ├── gate_controls.py
│   ├── state_panel.py
│   └── educational_cards.py
│
├── tests/
│   ├── test_bloch_math.py
│   ├── test_quantum_gates.py
│   └── test_gate_comparator.py
│
└── outputs/
    └── .gitkeep
```

---

## 9. Installation Instructions

```bash
git clone https://github.com/Litheswar/Bloch_Sphere_Visualizer.git
cd Bloch_Sphere_Visualizer
pip install -r requirements.txt
```

---

## 10. How to Run the Application

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

---

## 11. Dashboard Pages

1. **Quantum Playground:** Build custom gate sequences, load 8 preset examples, step forward/backward, inspect the 3D Bloch trajectory, view probability/amplitude charts, and examine the full state transition table.
2. **Bloch Sphere Explorer:** Inspect the 6 landmark states ($|0\rangle, |1\rangle, |+\rangle, |-\rangle, |+i\rangle, |-i\rangle$) with coordinates, probabilities, and geometric explanations.
3. **Gate Explorer:** Explore each gate (`X`, `Y`, `Z`, `H`, `S`, `T`, `Rx`, `Ry`, `Rz`, `U`) individually with live unitary matrices, angle sliders, and before/after comparisons.
4. **Phase Explorer:** Contrast global phase invariance ($e^{i\gamma}|\psi\rangle$) with relative phase rotation ($\frac{|0\rangle + e^{i\phi}|1\rangle}{\sqrt{2}}$) and Hadamard interference.
5. **Circuit Comparison Lab:** Compare two circuits side-by-side (`H → Z → H` vs `X`, `H → T → H` vs `Rx(π/4)`, or custom sequences) with fidelity, Bloch distance, and global-phase equivalence checks.
6. **Hardware Gate Decomposition:** Transpile circuits into native hardware basis gates (`rz`, `sx`, `x`) and compare gate counts, depth, and state fidelity.
7. **Learning Center:** 13 beginner-friendly interactive cards covering qubits, statevectors, Bloch geometry, gates, phase, equivalence, and transpilation.

---

## 12. Application Screenshots

### Quantum Playground
![Quantum Playground](outputs/screenshots/01_quantum_playground.png)

### Bloch Sphere Explorer
![Bloch Sphere Explorer](outputs/screenshots/02_bloch_sphere_explorer.png)

### Gate Explorer
![Gate Explorer](outputs/screenshots/03_gate_explorer.png)

### Phase Explorer
![Phase Explorer](outputs/screenshots/04_phase_explorer.png)

### Circuit Comparison Lab
![Circuit Comparison Lab](outputs/screenshots/05_circuit_comparison.png)
![Circuit Comparison Lab — Bloch & Circuits](outputs/screenshots/05_circuit_comparison_02.png)

### Hardware Gate Decomposition
![Hardware Gate Decomposition](outputs/screenshots/06_hardware_decomposition.png)

### Learning Center
![Learning Center](outputs/screenshots/07_learning_center.png)

---

## 13. Testing Instructions and Results

Run the automated test suite with:

```bash
python -m pytest -v
```

All **21 automated tests** across `tests/test_bloch_math.py`, `tests/test_quantum_gates.py`, and `tests/test_gate_comparator.py` pass, verifying:
- Reference states and poles without division-by-zero
- Benchmarks 1–6 (`|0⟩`, `X`, `H`, `H → Z`, `H → S`, `H → Z → H ≡ X`)
- Normalization and unit Bloch vector length across all gates
- Global phase invariance and relative phase equatorial motion
- Global-phase equivalence of `H → T → H` vs `Rx(π/4)`
- Hardware transpilation to `rz`, `sx`, `x` preserving fidelity and operator equivalence
- Input validation for invalid gate names and non-finite angles

---

## 14. Known Limitations

- **Ideal Simulator Only:** All calculations use Qiskit's ideal noiseless `Statevector` simulator; decoherence, gate errors, and real QPU hardware execution are not simulated.
- **Single-Qubit Scope:** Multi-qubit entanglement and two-qubit gates (e.g., `CNOT`, `CZ`) are outside the scope of this single-qubit Bloch sphere visualizer.

---

## 15. Future Improvements

- Add optional depolarizing/amplitude-damping noise models to visualize mixed states inside the Bloch sphere ($r < 1$).
- Support exporting circuits as OpenQASM 3.0 and saving PNG/HTML snapshots to `outputs/`.
- Add a two-qubit reduced-density-matrix Bloch sphere view for entangled states.

---

## 16. AI Assistance Disclosure

AI-assisted engineering tools were used during development for modular code scaffolding, test authoring, and documentation formatting, with all quantum calculations verified via Qiskit and automated Pytest benchmarks.
