# BPIP: Bengaluru Parking Intelligence Platform

Bengaluru Parking Intelligence Platform (BPIP) is a spatio-temporal forecasting application built on Bengaluru Traffic Police parking-violation records (Flipkart Gridlock Hackathon 2.0). It forecasts, a day ahead, how many illegal-parking tickets each ~110 m zone of the city will see in every hour, weights them by a congestion impact score, and generates patrol routing plans.

---

## Model Performance (test set: 22 unseen days, 18 Mar - 8 Apr 2024)

Every model forecasts tickets for all 7,814 zones x 24 hours of each test day, using only data from earlier days.
**Top-100 capture** is the share of all test tickets that fell in the 100 zones (1.3% of the city) the model ranked highest for that hour: how much enforcement it would catch.

| Model | Poisson deviance (lower is better) | RMSE | Top-100 capture |
| --- | --- | --- | --- |
| Last week, same hour | 0.333 | 0.353 | 13.2% |
| 7-day same-hour average | 0.230 | 0.259 | 30.7% |
| LightGBM, Poisson objective | 0.0728 | 0.246 | 39.0% |
| **SpatioTemporalNet (this model)** | **0.0725** | **0.246** | **40.4%** (40.4-41.2% over 3 seeds) |

MAE is about 0.018 for every model and is not useful here: over 99% of zone-hours have no ticket, so predicting zero almost everywhere already scores well on it.

### Why these numbers replaced the earlier RMSE 2.83
The first version reported validation RMSE 2.83. Re-running it showed three problems:
1. **The split was by zone, not by time.** Rows were sorted by zone id and the last 20% used for validation, so 0% of validation zones had been seen in training.
2. **Target leakage.** Each zone's average count was a feature, computed over all rows including validation. Predicting that average alone gives RMSE 2.84, about the same as the model's 2.83.
3. **Hours with no tickets were missing**, so the model never learned that most zone-hours are quiet, and the "1 hour ago" lag meant "the previous row", which could be days earlier.

The current pipeline splits by date (train 10 Nov - 29 Feb, validation 1-17 Mar, test 18 Mar - 8 Apr), includes every zone-hour with zero tickets, and builds every feature from earlier days only. Training, the baseline, the API and the Streamlit app share one feature function (`parking_core.py`), so the model is served with exactly the features it was trained on.

---

## 1. System Architecture

The application is structured as a decoupled full-stack system:
- **Backend API:** FastAPI (Python) serving predicted parking violations for ~7,814 spatial grid coordinates across Bengaluru.
- **Frontend Dashboard:** React, Vite, Tailwind CSS v4, and React-Leaflet representing hotspots on an interactive dark map along with enforcement administration controls.

---

## 2. The Spatio-Temporal Model

The predictive model is a custom PyTorch neural network trained on 298,445 Bengaluru Traffic Police parking-violation records (10 Nov 2023 - 8 Apr 2024). Latitude and longitude are rounded to 3 decimals, giving 7,814 zones of about 110 m x 110 m; the data becomes a 7,814 zones x 151 days x 24 hours table of ticket counts, zeros included.

### Features (all from days before the forecast day)
- Hour of day as sine/cosine, day of week, weekend flag
- Same hour yesterday, same hour on the same weekday last week, average of the same hour over the last 7 days
- The zone's average hourly count over the last 7 and 28 days

Count features are `log1p`-transformed and scaled with training-set statistics. In LightGBM, the 28-day zone average and the 7-day same-hour average carry most of the gain.

### Model Architecture (`SpatioTemporalNet`, in `parking_core.py`)
- **Spatial Embeddings:** a learned 32-dimensional vector for each of the 7,814 zones.
- **Temporal Feed-Forward:** the 9 features through Linear(128), batch normalization, GELU and dropout.
- **Fusion Layer:** both concatenated, then fully connected layers with GELU, batch normalization and dropout.
- **Output Activation:** Softplus, so predicted counts are always positive.
- **Training:** Poisson negative log-likelihood, AdamW with weight decay, OneCycleLR, gradient clipping, early stopping on validation Poisson deviance.

### Data note
Tickets are timestamped in UTC and converted to IST. Most are issued between 01:00 and 13:00 IST and almost none between 15:00 and 21:00 IST, which reflects when enforcement teams were working; the model learns this pattern from the data.

### Congestion Impact Calculation
- Predictions are scaled by a **3.0x multiplier** during peak hours (08:00-11:00 AM and 05:00-08:00 PM IST) to output a **Congestion Impact Score**. Off-peak hours use a 1.0x multiplier.

---

## 3. UI Features and Operation

The user interface follows a professional dark dashboard design inspired by modern administrative command centers. All actions are clean and emoji-free.

### Sidebar Controls
- **Target Date Selector:** Set the forecast date for predictions.
- **Target Hour Slider:** Smoothly adjust the target hour (00:00 to 23:00 IST). Updates the map and predictions immediately upon release (utilizes a 150ms debounce window to prevent API overloading).
- **Min Severity Filter:** Filter out minor coordinates (defaults to 0.5 impact threshold) to display only the main hotspots.
- **Max Rendering Density:** Dropdown options (100, 250, 500, or 1000 markers) to cap rendering elements on the map, ensuring fluid performance on low-spec client systems.
- **Critical Hotspots:** Lists the top 5 predicted violations and their calculated severity.

### Interactive Map
- Built using **React-Leaflet** with CartoDB Dark Matter tile coordinates.
- Displays predicted hotspots as colored circular markers:
  - **Red:** Critical impact (Score > 3)
  - **Orange:** High impact (Score 1.5 - 3)
  - **Yellow:** Moderate impact (Score 0.75 - 1.5)
  - **Blue:** Low impact (Score < 0.75)
- Clicking a marker opens a detailed popup containing coordinates, predicted offenses per hour, and dynamic impact multipliers.

### Administrative Operations Console
Located at the bottom of the map view, containing three administrative modules:
1. **Patrol and Towing Dispatcher:**
   - Input the number of available enforcement patrol units (range: 2 to 25).
   - Generates a dispatch schedule routing units to the top hotspots.
   - The table shows Route ID, Assigned Unit, Ward neighborhood, coordinates, severity, and directive (e.g. towing vs clamping).
   - Action buttons let you:
     - **Disseminate Warden Alerts:** Simulate sending routing instructions to field officers via SMS.
     - **Export Route Log:** Download the routing plan as a CSV file.
2. **Dynamic Tariff Advisor:**
   - Evaluates real-time predictions and suggests demand-based dynamic parking rate surcharges (up to +₹50/hour) to discourage illegal street parking.
   - Clicking "Enact Directive" simulates updating dynamic pricing schemas on smart meters.
3. **Shift Allocation Optimizer:**
   - Visualizes temporal model statistics and recommends traffic officer shift sizing (Shift Alpha: 60% force during morning peak, Shift Beta: 30% force during evening peak, Shift Gamma: 10% standard watch).

---

## 4. Installation and Setup

### Prerequisites
- Node.js (v18+) and npm
- Python (v3.10+) and pip or uv

### Step 1: Install and Run Backend
1. In the root project directory, install dependencies:
   ```bash
   pip install fastapi uvicorn pandas numpy torch
   # Or using uv:
   uv pip install fastapi uvicorn pandas numpy torch
   ```
2. The trained model (`best_model.pth`) and its serving state (`serving_state.npz`) are in the repository. To retrain, download the dataset (`jan to may police violation_anonymized791b166.csv`, public on [Hugging Face](https://huggingface.co/datasets/S-am19/parkwise-bengaluru-parking-data)) into the root folder, `pip install lightgbm`, and run `python 1_lightgbm_baseline.py` and `python 3_pytorch_training_pipeline.py` (about 1 minute each on a laptop GPU).
3. Start the backend API:
   ```bash
   python backend.py
   ```
   The backend will start and listen on `http://localhost:8000`.

### Step 2: Install and Run Frontend
1. Navigate to the `frontend/` directory:
   ```bash
   cd frontend
   ```
2. Install npm packages:
   ```bash
   npm install
   ```
3. Start the Vite development server:
   ```bash
   npm run dev
   ```
   Open `http://localhost:5173` in your web browser.

---

## 5. File Structure and Purpose

Below is the directory mapping of each file in this project and its specific purpose:

*   **[.gitignore](.gitignore):** Configures Git to exclude local virtual environments, dependency nodes (`node_modules`), text log outputs, IDE preferences, and large raw datasets from tracking.
*   **[1_lightgbm_baseline.py](1_lightgbm_baseline.py):** Baselines on the same split and features: last week same hour, 7-day same-hour average, and LightGBM with a Poisson objective.
*   **[2_pytorch_st_model.py](2_pytorch_st_model.py):** Quick sanity check that the network builds and outputs positive counts.
*   **[3_pytorch_training_pipeline.py](3_pytorch_training_pipeline.py):** Trains the network on the time-based split with Poisson loss and early stopping, reports test metrics, and saves `best_model.pth` and `serving_state.npz`.
*   **[4_generate_heatmap_and_impact.py](4_generate_heatmap_and_impact.py):** A utility script to perform offline predictions and compile them into a visual HTML leaflet document.
*   **[Proactive_Enforcement_Heatmap.html](Proactive_Enforcement_Heatmap.html):** A static offline map displaying high-risk violation nodes generated by the baseline analysis script.
*   **[SpatioTemporal_Parking_Model.ipynb](SpatioTemporal_Parking_Model.ipynb):** A Jupyter notebook detailing raw exploratory research, spatial coordinate mapping experiments, feature design trials, and PyTorch metric diagnostics.
*   **[app.py](app.py):** A Streamlit version of the dashboard (heatmap and priority list), using the same model and features as the API.
*   **[backend.py](backend.py):** The FastAPI server on port `8000`: takes a date and hour and returns the forecast count and impact score for every zone.
*   **[best_model.pth](best_model.pth):** The saved pretrained weights of our PyTorch spatial-temporal model used for server-side inference.
*   **[eda.py](eda.py) / [eda_stdlib.py](eda_stdlib.py):** Exploratory data analysis scripts that slice raw citations, plotting hourly frequency and weekday parking patterns.
*   **[parking_core.py](parking_core.py):** Shared data loading, feature building, model definition, evaluation metrics and prediction, used by every script above so training and serving match.
*   **[serving_state.npz](serving_state.npz):** Zone coordinates and the last 28 days of ticket counts, the history the API needs to build features.
*   **[frontend/](frontend/):** Folder containing the React and Vite frontend project environment:
    *   **[index.html](frontend/index.html):** Standard index loader, updated to import the `Inter` font family.
    *   **[package.json](frontend/package.json):** React dependencies (Leaflet, Lucide icons, Tailwind, Axios).
    *   **[postcss.config.js](frontend/postcss.config.js):** Configuration for Tailwind CSS v4 compilation.
    *   **[src/App.jsx](frontend/src/App.jsx):** The core dashboard code containing input controls, debouncing, Leaflet map markers, dynamic tariff logic, and dispatch routing tables.
    *   **[src/index.css](frontend/src/index.css):** Master CSS sheet configuring custom Tailwind styling tokens, scrollbars, and leaflet dark-mode adjustments.
