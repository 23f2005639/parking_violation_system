import { useState, useEffect, useMemo } from 'react'
import { MapContainer, TileLayer, CircleMarker, Popup } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'
import axios from 'axios'
import { Calendar, Clock, Activity, Shield, Cpu, Download, Send, Sliders, MapPin, AlertTriangle, Layers } from 'lucide-react'

// Map coordinates to Bangalore neighborhood names
const getBengaluruArea = (lat, lng) => {
  if (lat > 12.965 && lat < 12.985 && lng > 77.58 && lng < 77.61) return "MG Road / Central Business District";
  if (lat > 12.96 && lat < 12.99 && lng > 77.62 && lng < 77.66) return "Indiranagar Commercial Corridor";
  if (lat > 12.92 && lat < 12.95 && lng > 77.60 && lng < 77.64) return "Koramangala Tech & Retail Hub";
  if (lat > 12.91 && lat < 12.94 && lng > 77.56 && lng < 77.59) return "Jayanagar Residential & Market Zone";
  if (lat > 12.95 && lat < 13.00 && lng > 77.70 && lng < 77.76) return "Whitefield IT Corridor";
  if (lat > 12.82 && lat < 12.87 && lng > 77.65 && lng < 77.70) return "Electronic City Phase I & II";
  if (lat > 12.97 && lat < 12.99 && lng > 77.55 && lng < 77.58) return "Majestic / Kempegowda Bus Station Hub";
  return "Bengaluru Metropolitan Zone";
}

function App() {
  // UI states for sliders
  const [hour, setHour] = useState(9)
  const [date, setDate] = useState('2026-06-20')

  // Debounce state to avoid calling API too much
  const [debouncedHour, setDebouncedHour] = useState(9)
  const [debouncedDate, setDebouncedDate] = useState('2026-06-20')

  // State to hold API results
  const [hotspots, setHotspots] = useState([])
  const [status, setStatus] = useState('Active')
  const [loading, setLoading] = useState(false)

  // Map filters
  const [minImpact, setMinImpact] = useState(0.5)
  const [maxRenderCount, setMaxRenderCount] = useState(250)

  // Tab state and toast state
  const [activeTab, setActiveTab] = useState('dispatch')
  const [dispatchUnitCount, setDispatchUnitCount] = useState(10)
  const [toast, setToast] = useState(null)

  // Toast notification alert helper
  const triggerToast = (message) => {
    setToast(message)
    setTimeout(() => setToast(null), 4000)
  }

  // Handle debouncing
  useEffect(() => {
    const handler = setTimeout(() => {
      setDebouncedHour(hour)
      setDebouncedDate(date)
    }, 150)
    return () => clearTimeout(handler)
  }, [hour, date])

  // Fetch predictions from FastAPI backend
  const fetchPredictions = async (targetHour, targetDate) => {
    setLoading(true)
    try {
      const res = await axios.post('http://localhost:8000/predict', {
        date_str: targetDate,
        hour: parseInt(targetHour)
      })
      if (res.data.data) {
        setHotspots(res.data.data)
        setStatus(res.data.status)
      }
    } catch (err) {
      console.error("Connection error: ", err)
      setStatus('API Offline')
    }
    setLoading(false)
  }

  useEffect(() => {
    fetchPredictions(debouncedHour, debouncedDate)
  }, [debouncedHour, debouncedDate])

  // Filter and sort hotspots to render only important ones
  const filteredHotspots = useMemo(() => {
    const sorted = [...hotspots].sort((a, b) => b.impact - a.impact)
    return sorted
      .filter(point => point.impact >= minImpact)
      .slice(0, maxRenderCount)
  }, [hotspots, minImpact, maxRenderCount])

  // Get top 5 hotspots
  const topTargets = useMemo(() => {
    return [...hotspots]
      .sort((a, b) => b.impact - a.impact)
      .slice(0, 5)
  }, [hotspots])

  // Calculate police dispatch list based on top hotspots
  const computedDispatch = useMemo(() => {
    const sorted = [...hotspots].sort((a, b) => b.impact - a.impact);
    return sorted.slice(0, dispatchUnitCount).map((item, index) => {
      const routeId = `BTP-R-${(index + 1).toString().padStart(2, '0')}`;
      const areaName = getBengaluruArea(item.lat, item.lng);
      const unitName = `Towing Patrol ${(index + 1).toString().padStart(2, '0')}`;
      let severity = "Moderate";
      if (item.impact > 3) severity = "Critical";
      else if (item.impact > 1.5) severity = "High";

      let recommendedAction = "Digital Citation";
      if (severity === "Critical") recommendedAction = "Towing and Impound";
      else if (severity === "High") recommendedAction = "Wheel Clamping";

      return {
        routeId,
        unitName,
        areaName,
        lat: item.lat,
        lng: item.lng,
        violations: item.violations,
        impact: item.impact,
        severity,
        action: recommendedAction
      };
    });
  }, [hotspots, dispatchUnitCount]);

  // CSV downloader function
  const exportToCSV = () => {
    if (computedDispatch.length === 0) {
      triggerToast("No dispatch data available to export.")
      return
    }
    const headers = ["Route ID", "Assigned Unit", "Area Zone", "Latitude", "Longitude", "Predicted Violations", "Impact Score", "Severity", "Recommended Action"];
    const rows = computedDispatch.map(d => [
      d.routeId,
      d.unitName,
      d.areaName,
      d.lat.toFixed(5),
      d.lng.toFixed(5),
      d.violations.toFixed(2),
      d.impact.toFixed(2),
      d.severity,
      d.action
    ]);
    const csvContent = "data:text/csv;charset=utf-8," 
      + [headers.join(","), ...rows.map(e => e.join(","))].join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `BTP_Enforcement_Dispatch_${date}_Hour${hour}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    triggerToast("Dispatch log successfully exported to CSV.")
  }

  // Calculate dynamic pricing surcharge
  const tariffRecommendations = useMemo(() => {
    return [...hotspots]
      .sort((a, b) => b.impact - a.impact)
      .slice(0, 4)
      .map((item) => {
        const areaName = getBengaluruArea(item.lat, item.lng);
        let surcharge = 20;
        if (item.impact > 3) surcharge = 50;
        else if (item.impact > 1.5) surcharge = 35;
        
        return {
          areaName,
          baseRate: 30,
          surcharge,
          totalRate: 30 + surcharge,
          projectedReduction: Math.min(Math.round(item.impact * 2), 35)
        }
      });
  }, [hotspots]);

  // Alert simulation click handlers
  const handleAlertDispatch = () => {
    triggerToast("Command Dispatched: SMS routing instructions sent to BTP field officers.")
  }

  const handleTariffEnact = () => {
    triggerToast("Tariff Update: New dynamic pricing policies active on smart meters.")
  }

  // Get color based on target impact score
  const getColor = (impact) => {
    if (impact > 3) return '#ef4444' // red-500
    if (impact > 1.5) return '#f97316'  // orange-500
    if (impact > 0.75) return '#eab308'  // yellow-500
    return '#3b82f6'                  // blue-500
  }

  return (
    <div className="h-screen w-screen bg-zinc-950 text-zinc-100 flex flex-col font-sans overflow-hidden">
      {/* Professional Minimal Header */}
      <header className="bg-zinc-900 px-6 py-4 flex justify-between items-center border-b border-zinc-800 z-10 shrink-0">
        <div className="flex items-center gap-3">
          <Shield className="text-zinc-100 w-6 h-6 stroke-[1.5]" />
          <div>
            <h1 className="text-lg font-bold uppercase tracking-widest text-zinc-50">BPIP</h1>
            <p className="text-xs text-zinc-500 font-medium">Bengaluru Parking Intelligence Platform</p>
          </div>
        </div>
        <div className="flex gap-4">
          <div className="flex items-center gap-2 bg-zinc-950 px-3 py-1.5 rounded border border-zinc-800">
            <Cpu className="text-zinc-400 w-4 h-4 stroke-[1.5]" />
            <span className="font-mono text-xs text-zinc-400">Spatio-Temporal PyTorch Engine</span>
          </div>
        </div>
      </header>

      {/* Main Content Layout */}
      <div className="flex flex-1 overflow-hidden">
        
        {/* Left Sidebar Controls & Metadata */}
        <aside className="w-80 bg-zinc-900 border-r border-zinc-800 flex flex-col justify-between shrink-0 overflow-y-auto">
          <div className="p-5 space-y-6">
            
            {/* Forecast Setting Section */}
            <div className="space-y-4">
              <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
                <Clock className="w-4 h-4 text-zinc-400 stroke-[1.5]" />
                <h2 className="text-xs uppercase font-bold tracking-wider text-zinc-400">Forecast Settings</h2>
              </div>
              
              <div className="space-y-3">
                <div>
                  <label className="text-xs text-zinc-500 block mb-1">Target Date</label>
                  <input 
                    type="date" 
                    value={date} 
                    onChange={(e) => setDate(e.target.value)}
                    className="w-full bg-zinc-950 border border-zinc-800 rounded px-2.5 py-1.5 text-xs text-zinc-200 outline-none focus:border-zinc-500 transition-colors"
                  />
                </div>
                
                <div>
                  <div className="flex justify-between items-center text-xs mb-1">
                    <span className="text-zinc-500">Target Hour (IST)</span>
                    <span className="font-mono font-semibold text-zinc-300">{hour.toString().padStart(2, '0')}:00</span>
                  </div>
                  <input 
                    type="range" 
                    min="0" max="23" 
                    value={hour} 
                    onChange={(e) => setHour(parseInt(e.target.value))}
                    className="w-full accent-zinc-50 bg-zinc-950 h-1.5 rounded-lg appearance-none cursor-pointer"
                  />
                </div>
              </div>
            </div>

            {/* Performance Optimization Section */}
            <div className="space-y-4">
              <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
                <Sliders className="w-4 h-4 text-zinc-400 stroke-[1.5]" />
                <h2 className="text-xs uppercase font-bold tracking-wider text-zinc-400">Rendering Settings</h2>
              </div>

              <div className="space-y-3">
                <div>
                  <div className="flex justify-between items-center text-xs mb-1">
                    <span className="text-zinc-500">Min Severity Filter</span>
                    <span className="font-mono text-zinc-300 font-medium">{minImpact.toFixed(1)}</span>
                  </div>
                  <input 
                    type="range" 
                    min="0.5" max="5.0" step="0.5" 
                    value={minImpact} 
                    onChange={(e) => setMinImpact(parseFloat(e.target.value))}
                    className="w-full accent-zinc-50 bg-zinc-950 h-1.5 rounded-lg appearance-none cursor-pointer"
                  />
                </div>

                <div>
                  <label className="text-xs text-zinc-500 block mb-1">Max Rendering Density</label>
                  <select 
                    value={maxRenderCount}
                    onChange={(e) => setMaxRenderCount(parseInt(e.target.value))}
                    className="w-full bg-zinc-950 border border-zinc-800 rounded px-2 py-1.5 text-xs text-zinc-200 outline-none focus:border-zinc-500 cursor-pointer"
                  >
                    <option value={100}>100 Points (High Speed)</option>
                    <option value={250}>250 Points (Standard)</option>
                    <option value={500}>500 Points (Detailed)</option>
                    <option value={1000}>1000 Points (Heavy)</option>
                  </select>
                </div>
              </div>
            </div>

            {/* Traffic Status Indicator */}
            <div className={`p-3 rounded border ${status.includes('Rush') ? 'bg-zinc-900 border-red-900/50' : 'bg-zinc-900 border-zinc-800'} flex items-center gap-3`}>
              <Activity className={`w-4 h-4 ${status.includes('Rush') ? 'text-red-400 animate-pulse' : 'text-zinc-400'}`} />
              <div>
                <p className="text-[10px] text-zinc-500 uppercase tracking-wider font-semibold">Temporal Period Status</p>
                <p className={`text-xs font-bold ${status.includes('Rush') ? 'text-red-400' : 'text-zinc-300'}`}>{status}</p>
              </div>
            </div>

            {/* Primary Dispatch Targets (Live computed List) */}
            <div className="space-y-3">
              <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
                <AlertTriangle className="w-4 h-4 text-zinc-400 stroke-[1.5]" />
                <h2 className="text-xs uppercase font-bold tracking-wider text-zinc-400">Critical Hotspots</h2>
              </div>
              
              {loading ? (
                <div className="text-zinc-600 text-xs py-2 font-mono">Computing spatial tensors...</div>
              ) : (
                <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                  {topTargets.map((t, i) => (
                    <div key={i} className="bg-zinc-950 p-2.5 rounded border border-zinc-800 text-xs">
                      <div className="flex justify-between items-start mb-1">
                        <span className="font-mono text-[10px] text-zinc-500">{getBengaluruArea(t.lat, t.lng)}</span>
                        <span className="bg-zinc-800 text-zinc-300 text-[10px] px-1.5 py-0.5 rounded font-mono font-bold">Severity: {t.impact.toFixed(1)}</span>
                      </div>
                      <div className="text-zinc-300 font-mono text-[11px]">Predicted Violations: {t.violations.toFixed(2)}/hr</div>
                    </div>
                  ))}
                </div>
              )}
            </div>

          </div>

          {/* Footer of Sidebar */}
          <div className="p-4 border-t border-zinc-800 bg-zinc-950/50">
            <p className="text-[10px] text-zinc-600 text-center font-mono">BPIP Command Module | Version 2.4.0</p>
          </div>
        </aside>

        {/* Right Dashboard Body (Split: Map Top, Gov Admin Console Bottom) */}
        <main className="flex-1 flex flex-col relative overflow-hidden">
          
          {/* Map Section */}
          <div className="flex-grow relative bg-zinc-950">
            <MapContainer 
              center={[12.9716, 77.5946]} 
              zoom={12} 
              className="w-full h-full"
              zoomControl={true}
            >
              <TileLayer
                url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              />
              
              {/* Render Leaflet circles */}
              {filteredHotspots.map((point) => (
                <CircleMarker
                  key={`${point.lat}-${point.lng}`} 
                  center={[point.lat, point.lng]}
                  radius={Math.min(point.impact * 1.8, 22)}
                  pathOptions={{
                    color: getColor(point.impact),
                    fillColor: getColor(point.impact),
                    fillOpacity: 0.6,
                    weight: 1
                  }}
                >
                  <Popup>
                    <div className="p-1 font-sans text-xs">
                      <p className="font-bold border-b border-zinc-800 pb-1 mb-1 text-zinc-200">{getBengaluruArea(point.lat, point.lng)}</p>
                      <p className="text-zinc-400">Coordinates: <span className="font-mono text-zinc-300 text-[10px]">{point.lat.toFixed(4)}, {point.lng.toFixed(4)}</span></p>
                      <p className="text-zinc-400">Predicted Offenses: <span className="text-zinc-100 font-bold">{point.violations.toFixed(2)}/hr</span></p>
                      <p className="text-zinc-400">Traffic Penalty multiplier: <span className="font-mono text-zinc-300 font-bold">{status.includes('Rush') ? '3.0x' : '1.0x'}</span></p>
                      <p className="text-zinc-400">Congestion Impact: <span className="font-bold" style={{color: getColor(point.impact)}}>{point.impact.toFixed(2)}</span></p>
                    </div>
                  </Popup>
                </CircleMarker>
              ))}
            </MapContainer>

            {/* Map Floating Summary Stats Overlay */}
            <div className="absolute top-4 right-4 z-[400] pointer-events-none">
              <div className="bg-zinc-900/90 backdrop-blur border border-zinc-800 p-4 rounded shadow-2xl flex gap-6 pointer-events-auto">
                <div>
                  <p className="text-[10px] text-zinc-500 uppercase tracking-wider font-semibold">Rendered Zones</p>
                  <p className="text-lg font-bold font-mono text-zinc-100">{filteredHotspots.length} <span className="text-[10px] text-zinc-500 font-normal">of {hotspots.length}</span></p>
                </div>
                <div className="border-l border-zinc-800 pl-4">
                  <p className="text-[10px] text-zinc-500 uppercase tracking-wider font-semibold">Highest Severity</p>
                  <p className="text-lg font-bold font-mono text-red-400">
                    {hotspots.length > 0 ? Math.max(...hotspots.map(h => h.impact)).toFixed(1) : '0.0'}
                  </p>
                </div>
              </div>
            </div>
          </div>

          {/* Government of Bengaluru Action Portal (Bottom Section) */}
          <section className="h-80 border-t border-zinc-800 bg-zinc-900 flex flex-col shrink-0 overflow-hidden">
            
            {/* Tabs Bar */}
            <div className="bg-zinc-950 px-6 border-b border-zinc-800 flex justify-between items-center shrink-0">
              <div className="flex gap-1">
                <button 
                  onClick={() => setActiveTab('dispatch')}
                  className={`px-4 py-3 text-xs uppercase tracking-wider font-bold border-b-2 transition-colors ${activeTab === 'dispatch' ? 'border-zinc-100 text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-300'}`}
                >
                  Patrol and Towing Dispatcher
                </button>
                <button 
                  onClick={() => setActiveTab('tariff')}
                  className={`px-4 py-3 text-xs uppercase tracking-wider font-bold border-b-2 transition-colors ${activeTab === 'tariff' ? 'border-zinc-100 text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-300'}`}
                >
                  Dynamic Tariff Advisor
                </button>
                <button 
                  onClick={() => setActiveTab('optimizer')}
                  className={`px-4 py-3 text-xs uppercase tracking-wider font-bold border-b-2 transition-colors ${activeTab === 'optimizer' ? 'border-zinc-100 text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-300'}`}
                >
                  Shift Allocation Optimizer
                </button>
              </div>
              <div className="text-xs text-zinc-400 font-mono flex items-center gap-1.5 uppercase font-semibold">
                <Layers className="w-3.5 h-3.5" /> Administrative Tools
              </div>
            </div>

            {/* Tab Contents */}
            <div className="flex-grow p-6 overflow-y-auto bg-zinc-900/50">
              
              {/* Tab 1: Enforcement Unit Router */}
              {activeTab === 'dispatch' && (
                <div className="space-y-4">
                  <div className="flex justify-between items-start gap-4">
                    <div className="space-y-1">
                      <h3 className="text-sm font-semibold text-zinc-200">Municipal Enforcement Dispatch Planner</h3>
                      <p className="text-xs text-zinc-500">Allocate towing patrols and citation officers directly to the highest predicted violation coordinates.</p>
                    </div>
                    <div className="flex items-center gap-4 bg-zinc-950 p-2 rounded border border-zinc-800">
                      <div className="flex flex-col">
                        <label className="text-[9px] uppercase tracking-wider text-zinc-500 font-bold">Deploy Units</label>
                        <span className="font-mono text-sm font-bold text-zinc-100">{dispatchUnitCount} Patrols</span>
                      </div>
                      <input 
                        type="range" 
                        min="2" max="25" 
                        value={dispatchUnitCount} 
                        onChange={(e) => setDispatchUnitCount(parseInt(e.target.value))}
                        className="w-32 accent-zinc-50"
                      />
                    </div>
                  </div>

                  {/* Dispatch Table */}
                  <div className="border border-zinc-800 rounded overflow-hidden">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead>
                        <tr className="bg-zinc-950 border-b border-zinc-800 text-zinc-500 font-mono uppercase tracking-wider">
                          <th className="p-2.5 pl-4 font-normal">Route ID</th>
                          <th className="p-2.5 font-normal">Assigned Unit</th>
                          <th className="p-2.5 font-normal">Area / Target Zone</th>
                          <th className="p-2.5 font-normal">Target Coordinate</th>
                          <th className="p-2.5 font-normal">Impact Severity</th>
                          <th className="p-2.5 pr-4 font-normal">Directive</th>
                        </tr>
                      </thead>
                      <tbody>
                        {computedDispatch.map((disp, i) => (
                          <tr key={i} className="border-b border-zinc-800/60 hover:bg-zinc-800/40 font-mono text-[11px] text-zinc-300">
                            <td className="p-2.5 pl-4 text-zinc-400">{disp.routeId}</td>
                            <td className="p-2.5 font-medium">{disp.unitName}</td>
                            <td className="p-2.5 text-zinc-200 font-sans">{disp.areaName}</td>
                            <td className="p-2.5 text-zinc-500 text-[10px]">{disp.lat.toFixed(4)}, {disp.lng.toFixed(4)}</td>
                            <td className="p-2.5">
                              <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold ${
                                disp.severity === 'Critical' ? 'bg-red-950 text-red-400 border border-red-900/50' : 
                                disp.severity === 'High' ? 'bg-orange-950 text-orange-400 border border-orange-900/50' : 
                                'bg-zinc-950 text-zinc-400 border border-zinc-800'
                              }`}>
                                {disp.severity}
                              </span>
                            </td>
                            <td className="p-2.5 pr-4 text-zinc-400 font-sans">{disp.action}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Actions buttons */}
                  <div className="flex gap-3 justify-end pt-2">
                    <button 
                      onClick={exportToCSV}
                      className="bg-zinc-950 border border-zinc-800 hover:bg-zinc-800 hover:text-white text-zinc-300 px-3 py-2 rounded text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5 stroke-[1.5]" /> Export Route Log (CSV)
                    </button>
                    <button 
                      onClick={handleAlertDispatch}
                      className="bg-zinc-100 hover:bg-zinc-200 text-zinc-950 px-3 py-2 rounded text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
                    >
                      <Send className="w-3.5 h-3.5" /> Disseminate Warden Alerts
                    </button>
                  </div>
                </div>
              )}

              {/* Tab 2: Dynamic Tariff Advisor */}
              {activeTab === 'tariff' && (
                <div className="space-y-4">
                  <div className="space-y-1">
                    <h3 className="text-sm font-semibold text-zinc-200">Dynamic Parking Congestion Tariffs</h3>
                    <p className="text-xs text-zinc-500">Deter illegal street parking and decrease grid congestion by setting demand-based dynamic pricing premiums in real-time.</p>
                  </div>

                  <div className="grid grid-cols-4 gap-4">
                    {tariffRecommendations.map((t, idx) => (
                      <div key={idx} className="bg-zinc-950 p-4 border border-zinc-800 rounded space-y-3 font-mono">
                        <div className="space-y-1">
                          <p className="text-[10px] text-zinc-500 font-sans uppercase font-bold tracking-wider truncate">{t.areaName}</p>
                          <p className="text-lg font-bold text-zinc-200">Total: ₹{t.totalRate}/hr</p>
                        </div>
                        <div className="text-[11px] space-y-1 border-t border-zinc-900 pt-2 text-zinc-400">
                          <p className="flex justify-between"><span>Base Tariff:</span> <span className="text-zinc-300">₹{t.baseRate}</span></p>
                          <p className="flex justify-between"><span>Peak Premium:</span> <span className="text-red-400">+₹{t.surcharge}</span></p>
                          <p className="flex justify-between border-t border-zinc-900/60 pt-1 text-[10px] text-zinc-500 font-sans font-bold">
                            <span>Projected Congestion Squeeze:</span>
                            <span className="text-zinc-300">-{t.projectedReduction}%</span>
                          </p>
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="flex justify-end pt-2">
                    <button 
                      onClick={handleTariffEnact}
                      className="bg-zinc-100 hover:bg-zinc-200 text-zinc-950 px-4 py-2 rounded text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
                    >
                      Enact Dynamic Tariff Directive
                    </button>
                  </div>
                </div>
              )}

              {/* Tab 3: Shift Allocation Optimizer */}
              {activeTab === 'optimizer' && (
                <div className="space-y-4">
                  <div className="space-y-1">
                    <h3 className="text-sm font-semibold text-zinc-200">Temporal Shift Allocation</h3>
                    <p className="text-xs text-zinc-500">Deploy civil traffic defense force human resources based on historical peaks computed by the spatio-temporal AI model.</p>
                  </div>

                  <div className="grid grid-cols-3 gap-6">
                    <div className="bg-zinc-950 p-4 border border-zinc-800 rounded flex flex-col justify-between">
                      <div className="space-y-1">
                        <span className="text-[9px] uppercase tracking-wider text-zinc-500 font-bold font-mono">Shift Alpha (Morning Peak)</span>
                        <h4 className="text-sm font-bold text-zinc-200">08:00 - 12:00 IST</h4>
                        <p className="text-xs text-zinc-400 font-sans pt-2">Morning rush hours are critical commercial zone bottlenecks. Dynamic pricing and intensive patrols recommended.</p>
                      </div>
                      <div className="border-t border-zinc-800 pt-3 mt-3 flex justify-between items-center">
                        <span className="text-xs text-zinc-500 font-mono">Allocation Factor:</span>
                        <span className="bg-red-950 text-red-400 font-mono text-xs px-2 py-0.5 rounded font-bold border border-red-900/50">60% Force</span>
                      </div>
                    </div>

                    <div className="bg-zinc-950 p-4 border border-zinc-800 rounded flex flex-col justify-between">
                      <div className="space-y-1">
                        <span className="text-[9px] uppercase tracking-wider text-zinc-500 font-bold font-mono">Shift Beta (Evening Peak)</span>
                        <h4 className="text-sm font-bold text-zinc-200">17:00 - 21:00 IST</h4>
                        <p className="text-xs text-zinc-400 font-sans pt-2">Evening retail and market congestion points require high presence. Dynamic clamp deployment advised.</p>
                      </div>
                      <div className="border-t border-zinc-800 pt-3 mt-3 flex justify-between items-center">
                        <span className="text-xs text-zinc-500 font-mono">Allocation Factor:</span>
                        <span className="bg-orange-950 text-orange-400 font-mono text-xs px-2 py-0.5 rounded font-bold border border-orange-900/50">30% Force</span>
                      </div>
                    </div>

                    <div className="bg-zinc-950 p-4 border border-zinc-800 rounded flex flex-col justify-between">
                      <div className="space-y-1">
                        <span className="text-[9px] uppercase tracking-wider text-zinc-500 font-bold font-mono">Shift Gamma (Standard Watch)</span>
                        <h4 className="text-sm font-bold text-zinc-200">12:00 - 17:00 IST</h4>
                        <p className="text-xs text-zinc-400 font-sans pt-2">Standard hours reflect lower violation densities. Recommended standard patrol cycle spacing.</p>
                      </div>
                      <div className="border-t border-zinc-800 pt-3 mt-3 flex justify-between items-center">
                        <span className="text-xs text-zinc-500 font-mono">Allocation Factor:</span>
                        <span className="bg-zinc-900 text-zinc-400 font-mono text-xs px-2 py-0.5 rounded font-bold border border-zinc-800">10% Force</span>
                      </div>
                    </div>
                  </div>
                </div>
              )}

            </div>
          </section>

        </main>
      </div>

      {/* Modern Fixed Bottom-Right Toast Alerts (Mimics shadcn/ui toast behavior, strictly no emojis) */}
      {toast && (
        <div className="fixed bottom-6 right-6 z-[9999] bg-zinc-900 border border-zinc-800 shadow-2xl px-4 py-3 rounded flex items-center gap-3 max-w-sm animate-in fade-in slide-in-from-bottom-4 duration-300">
          <div className="w-2 h-2 rounded-full bg-zinc-100 animate-pulse"></div>
          <div>
            <p className="text-xs font-semibold text-zinc-100">Notification</p>
            <p className="text-[11px] text-zinc-400 mt-0.5 font-sans leading-tight">{toast}</p>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
