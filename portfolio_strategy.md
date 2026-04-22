# GitHub Portfolio Strategy for ML, Numerics, and Graduate School

## Portfolio thesis

Your public GitHub should tell one coherent story:

> I build research-grade machine learning systems for scientific and numerical problems, and I can turn messy experiments into reproducible tools.

Do not present every repository as equally important. A strong portfolio is not a landfill with confidence. It is a small set of polished artifacts with clear research questions, reproducible commands, and visible evidence that you understand both math and software.

## Recommended pinned repositories

Use GitHub's six pinned slots differently depending on target.

### ML research / ML engineering

1. `stoked-semantic`  
   Flagship research repo. It shows controlled probing experiments, ablations, and higher-order interaction testing.

2. `Machinator`  
   Best engineering/tooling repo. It shows CLI design, typed validation, workspace orchestration, and packaging.

3. `ntrno_stblty_clssfr`  
   Scientific ML classifier. Rename it before pinning: `neutrino-stability-classifier`.

4. `mtl_mlp_pipeline_project`  
   Multi-task PyTorch pipeline. Useful for engineering roles, but clean outputs/logs before pinning.

5. `yoyoML`  
   Data inspection and ML-readiness diagnostics. Good if polished into a small useful package.

6. `my-site`  
   Keep pinned only if the site presents your research cleanly and links to PDFs, demos, and selected repos.

### Numerics / scientific computing

1. `RsDec`  
   Flagship numerics repo if you add tests, examples, and diagrams.

2. `mesh-relaxer`  
   Good visual companion to `RsDec`; keep public if it has a clean demo and screenshots.

3. `Dodo`  
   Scientific ML closure work. Make this the canonical neutrino residual-closure repo, or merge it with `Rheidae`.

4. `Rheidae`  
   Keep public only if it has a distinct purpose from `Dodo`; otherwise archive or redirect to the canonical repo.

5. `qubit_rl_starter`  
   Solid applied dynamics/control project. Rename if you want it to feel less like a tutorial.

6. `stoked-semantic`  
   Still useful because it shows experimental design and representation analysis.

### Graduate school

1. `stoked-semantic`  
   Most important for research taste and experimental discipline.

2. `RsDec`  
   Shows mathematical software and numerical methods.

3. `Dodo`  
   Shows physics-informed ML and research-domain work.

4. `Machinator`  
   Shows you can build infrastructure instead of merely running notebooks and hoping they become science.

5. `qubit_rl_starter`  
   Shows interest in dynamics, control, and reinforcement learning.

6. `my-site`  
   Use as the front door: research statement, selected projects, CV, papers/posters, and contact.

## Keep public

These should remain public after cleanup:

- `stoked-semantic`
- `Machinator`
- `RsDec`
- `mesh-relaxer`
- `Dodo` or `Rheidae` as the canonical neutrino residual-closure repo
- `ntrno_stblty_clssfr`, renamed
- `mtl_mlp_pipeline_project`, if cleaned and framed as infrastructure
- `yoyoML`, if cleaned into a package/tool
- `qubit_rl_starter`, if framed as dynamics/control rather than a toy starter
- `my-site`
- `homebrew-tap`, only because it supports Machinator installation
- `random-variable-plot`, as a small mathematical visualization artifact

## Archive, private, or unpin

These should not sit on the public front page:

- `project-name`: empty repository. Delete or private.
- `Mkdir_Canv`: one-file HTML artifact with no context. Private unless it becomes a useful tool.
- `falling_obj`: no README, no visible purpose yet. Private until expanded.
- `workspace`: interesting idea, but rough and potentially distracting. Private or archive until sanitized.
- `tmp-machinator`: merge into `Machinator` or archive with a redirect README.
- `makefile-orchestrator`: superseded by `Machinator`; also appears to contain environment artifacts. Archive after extracting useful ideas.
- `kfac-jax`: forked upstream project. Do not pin unless you made meaningful contributions.
- `automised_latex_template`: old fork/template. Not part of your story.

## Naming fixes

Rename cryptic repositories before putting them in front of committees or recruiters:

- `ntrno_stblty_clssfr` -> `neutrino-stability-classifier`
- `mtl_mlp_pipeline_project` -> `multitask-neutrino-mlp`
- `stoked-semantic` -> keep if intentional; otherwise `higher-order-semantic-probes`
- `RsDec` -> `rsdec` or `rust-dec`
- `mesh-relaxer` -> keep
- `Dodo` -> `neutrino-residual-closure` if you want it to be serious
- `Rheidae` -> archive or rename only if it remains distinct
- `yoyoML` -> `ml-data-inspector`
- `qubit_rl_starter` -> `qubit-rl-control`

## What every public README needs

Every serious README should answer these, in this order:

1. What is this?
2. Why does it matter?
3. What is the technical contribution?
4. How do I run the smallest demo?
5. What are the main results or expected outputs?
6. What should a reviewer look at first?
7. What is still unfinished?

Human readers are tragically finite. Make the first 30 seconds count.
