# BPIP: Bengaluru Parking Intelligence Platform

Bengaluru Parking Intelligence Platform (BPIP) is a smart spatial-temporal forecasting application designed for the Bengaluru Traffic Police (BTP) and Bruhat Bengaluru Mahanagara Palike (BBMP). The platform predicts illegal parking hotspots across the city in real-time, calculates their congestion impact, and generates optimal officer routing plans to mitigate traffic gridlock.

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
