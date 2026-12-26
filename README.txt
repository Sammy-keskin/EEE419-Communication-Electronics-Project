# EEE419 Communication Electronics — Term Project (Topic 6)

![University](https://shields.io)
![Python](https://shields.io)
![SPICE](https://shields.io)

Simulation code and circuit netlists for the **EEE419 Communication Electronics** end-of-term project (Topic 6) at **Gazi University** *(December 2026)*.

---

## 📁 Repository Structure

| Folder | Description |
| :--- | :--- |
| **`python/`** | • `make_figures.py` — Main simulation scripts<br>• `extra_studies.py` — Mutual information, sigma-delta, receiver noise & filter tolerance<br>• `draw_schematics.py` — Circuit diagrams |
| **`spice/`** | `ngspice` netlists for the 5th-order anti-aliasing filter (AC & transient) and sample-and-hold circuit |
| **`figs/`** | Generated simulation plots and circuit figures used in the report |

---

## ⚙️ Prerequisites

* **Python 3**
* **ngspice 42**

---

## 🚀 How to Run

> **⚠️ Important:** Run the SPICE netlists first, as `make_figures.py` depends on their output files.

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run SPICE Simulations
```bash
cd spice
ngspice -b aaf5.cir
ngspice -b aaf5_tran.cir
ngspice -b sh.cir
```

### 3. Generate Figures & Results
```bash
cd ../python
python3 make_figures.py
python3 extra_studies.py
python3 draw_schematics.py
```

All generated figures are saved to `figs/`, and numerical results are printed directly to the console.
