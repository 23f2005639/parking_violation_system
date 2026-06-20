# BPIP: Bengaluru Parking Intelligence Platform

Bengaluru Parking Intelligence Platform (BPIP) is a smart spatial-temporal forecasting application designed for the Bengaluru Traffic Police (BTP) and Bruhat Bengaluru Mahanagara Palike (BBMP). The platform predicts illegal parking hotspots across the city in real-time, calculates their congestion impact, and generates optimal officer routing plans to mitigate traffic gridlock.

---

## Model Performance & Validation Results

The Spatio-Temporal PyTorch model was evaluated on validation data splits and achieved the following metrics:
- **Best Validation RMSE:** 2.8316
- **Validation MAE:** 1.5892
- **Training Poisson Loss:** -0.4641 (at optimal Epoch 06)
- **Optimal Checkpoint:** Epoch 06 (restored after early stopping triggered at Epoch 09)

---

## 1. System Architecture

The application is structured as a decoupled full-stack system:
- **Backend API:** FastAPI (Python) serving predicted parking violations for ~7,814 spatial grid coordinates across Bengaluru.
- **Frontend Dashboard:** React, Vite, Tailwind CSS v4, and React-Leaflet representing hotspots on an interactive dark map along with enforcement administration controls.

---

## 2. The Spatio-Temporal Model

The predictive model is a custom PyTorch deep learning neural network trained on historical police parking citation logs in Bengaluru.

### Model Architecture (`SpatioTemporalNet`)
- **Spatial Embeddings:** Learns a 32-dimensional embedding representation for each of the 7,814 spatial grids, capturing localized structural parking risk.
- **Temporal Feed-Forward:** Takes 7 cyclic and administrative temporal inputs:
  - Hour of day (represented as sine/cosine components to model temporal continuity)
  - Day of week
  - Weekend indicator flag
  - Historical grid violation frequency mean and standard deviation
- **Fusion Layer:** Combines spatial and temporal embedding tensors, passing them through fully connected layers with GELU activations, batch normalization, and dropout to prevent overfitting.
- **Output Activation:** Softplus activation to ensure positive-only violation counts.
- **Loss Function:** Trained using custom Poisson Loss to model sparse counting events (tickets issued per hour).

### Congestion Impact Calculation
- Predictions are scaled by a **3.0x multiplier** during peak hours (08:00-11:00 AM and 05:00-08:00 PM IST) to output a **Congestion Impact Score**. Off-peak hours use a 1.0x multiplier.

---

## 3. UI Features and Operation

The user interface follows a professional dark dashboard design inspired by modern administrative command centers. All actions are clean and emoji-free.

### Sidebar Controls
- **Target Date Selector:** Set the forecast date for predictions.
- **Target Hour Slider:** Smoothly adjust the target hour (00:00 to 23:00 IST). Updates the map and predictions immediately upon release (utilizes a 150ms debounce window to prevent API overloading).
- **Min Severity Filter:** Filter out minor coordinates (defaults to 1.5 impact threshold) to display only critical violations.
- **Max Rendering Density:** Dropdown options (100, 250, 500, or 1000 markers) to cap rendering elements on the map, ensuring fluid performance on low-spec client systems.
- **Critical Hotspots:** Lists the top 5 predicted violations and their calculated severity.

### Interactive Map
- Built using **React-Leaflet** with CartoDB Dark Matter tile coordinates.
- Displays predicted hotspots as colored circular markers:
  - **Red:** Critical impact (Score > 15)
  - **Orange:** High impact (Score 8 - 15)
  - **Yellow:** Moderate impact (Score 3 - 8)
  - **Blue:** Low impact (Score < 3)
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
   pip install fastapi uvicorn pandas numpy torch scikit-learn
   # Or using uv:
   uv pip install fastapi uvicorn pandas numpy torch scikit-learn
   ```
2. Make sure you have the files `best_model.pth` and `grid_metadata.csv` in the root folder.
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

*   **[.gitignore](file:///home/shreyas/Desktop/comp/.gitignore):** Configures Git to exclude local virtual environments, dependency nodes (`node_modules`), text log outputs, IDE preferences, and large raw datasets from tracking.
*   **[1_lightgbm_baseline.py](file:///home/shreyas/Desktop/comp/1_lightgbm_baseline.py):** A baseline LightGBM model configuration script used to establish early prediction benchmark scores.
*   **[2_pytorch_st_model.py](file:///home/shreyas/Desktop/comp/2_pytorch_st_model.py):** Contains the standalone definition class for the Spatio-Temporal PyTorch network.
*   **[3_pytorch_training_pipeline.py](file:///home/shreyas/Desktop/comp/3_pytorch_training_pipeline.py):** The model training execution script that processes spatial grouping, runs epochs using Poisson Loss, tracks validation metrics, handles early stopping, and exports the final model weights.
*   **[4_generate_heatmap_and_impact.py](file:///home/shreyas/Desktop/comp/4_generate_heatmap_and_impact.py):** A utility script to perform offline predictions and compile them into a visual HTML leaflet document.
*   **[Proactive_Enforcement_Heatmap.html](file:///home/shreyas/Desktop/comp/Proactive_Enforcement_Heatmap.html):** A static offline map displaying high-risk violation nodes generated by the baseline analysis script.
*   **[SpatioTemporal_Parking_Model.ipynb](file:///home/shreyas/Desktop/comp/SpatioTemporal_Parking_Model.ipynb):** A Jupyter notebook detailing raw exploratory research, spatial coordinate mapping experiments, feature design trials, and PyTorch metric diagnostics.
*   **[app.py](file:///home/shreyas/Desktop/comp/app.py):** A legacy Streamlit application file containing the original prototype dashboard.
*   **[backend.py](file:///home/shreyas/Desktop/comp/backend.py):** The FastAPI server script that boots on port `8000`, processes request variables, performs vector calculations, and feeds predicted counts back to the client.
*   **[best_model.pth](file:///home/shreyas/Desktop/comp/best_model.pth):** The saved pretrained weights of our PyTorch spatial-temporal model used for server-side inference.
*   **[eda.py](file:///home/shreyas/Desktop/comp/eda.py) / [eda_stdlib.py](file:///home/shreyas/Desktop/comp/eda_stdlib.py):** Exploratory data analysis scripts that slice raw citations, plotting hourly frequency and weekday parking patterns.
*   **[grid_metadata.csv](file:///home/shreyas/Desktop/comp/grid_metadata.csv):** Contains coordinate grids, unique indices, and historical mean records for prediction lookups.
*   **[frontend/](file:///home/shreyas/Desktop/comp/frontend/):** Folder containing the React and Vite frontend project environment:
    *   **[index.html](file:///home/shreyas/Desktop/comp/frontend/index.html):** Standard index loader, updated to import the `Inter` font family.
    *   **[package.json](file:///home/shreyas/Desktop/comp/frontend/package.json):** React dependencies (Leaflet, Lucide icons, Tailwind, Axios).
    *   **[postcss.config.js](file:///home/shreyas/Desktop/comp/frontend/postcss.config.js):** Configuration for Tailwind CSS v4 compilation.
    *   **[src/App.jsx](file:///home/shreyas/Desktop/comp/frontend/src/App.jsx):** The core dashboard code containing input controls, debouncing, Leaflet map markers, dynamic tariff logic, and dispatch routing tables.
    *   **[src/index.css](file:///home/shreyas/Desktop/comp/frontend/src/index.css):** Master CSS sheet configuring custom Tailwind styling tokens, scrollbars, and leaflet dark-mode adjustments.
