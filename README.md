# Mesh Relaxer

A Rust/WGPU mesh relaxation viewer built around Discrete Exterior Calculus-style geometric operators.

## Overview

Mesh Relaxer is an interactive simulation project for visualizing geometric relaxation on meshes. It is a useful companion project to `RsDec`: `RsDec` can be the mathematical core, while this repository shows the ideas moving on screen like they have somewhere to be.

## Why this exists

Numerical geometry projects are easier to evaluate when reviewers can see the geometry evolve. This project should present a small, visual demonstration of mesh relaxation, energy descent, or smoothing dynamics.

## Run the viewer

```bash
git clone https://github.com/jmcguigan10/mesh-relaxer.git
cd mesh-relaxer
cargo run --release --bin viewer
```

## Suggested demo section

Add screenshots or a GIF here.

Example:

```text
initial mesh  →  relaxed mesh
energy: 1.000 → 0.137
iterations: 500
step size: 0.01
```

## Repository layout

```text
src/              Rust source
Cargo.toml        Rust package manifest
README.md         project documentation
```

## What to add before pinning

- Screenshot or GIF of the viewer.
- A short mathematical description of the relaxation energy.
- A command-line mode that runs without opening the viewer.
- A small benchmark or convergence plot.
- A note explaining whether this depends on `RsDec` or implements separate operators.

## Reviewer guide

A reviewer should be able to answer these in under one minute:

- What energy or objective is being minimized?
- What update rule is used?
- What mesh format is supported?
- What does the viewer show?
- How does this relate to DEC?

## Limitations

The current version appears to be a compact visual prototype. That is fine, but label it honestly. A small working simulator beats a vague “framework” every day except marketing day, which is apparently every day.

## License

Add or confirm the license.
