# IGN-V6 sizing notebook

The full IGN-V6 sizing in one notebook: E2 ignition power estimate, coupled operating point, feed envelope, trim sets, sensitivities, geometry checks, and the chamber side cut and spray layout. Change the Inputs cell and run all; it writes `../results/ign_v6_results.csv` (not in git). `swirl_element.py` is the swirl element sizing the notebook imports.

The same notebook lives in `e2-propulsion-tools/torch_igniter_analysis/ign_v6/`; keep the two copies in step. For quick design changes and test evaluation use the app instead (`torch_igniter/`, select *IGN-V6 swirl*).

```bash
pip install numpy scipy pandas matplotlib cantera CoolProp jupyter ipywidgets
jupyter notebook ign_v6_sizing.ipynb
```
