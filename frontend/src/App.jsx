import { Routes, Route, NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Sparkles,
  Search,
  BarChart3,
  Cpu,
  Wand2,
} from 'lucide-react';
import Dashboard from './pages/Dashboard';
import Recommendations from './pages/Recommendations';
import Explorer from './pages/Explorer';
import NLPExplorer from './pages/NLPExplorer';

function App() {
  return (
    <>
      <div className="app-bg-glow" />
      <div className="app-layout">
        {/* Sidebar */}
        <nav className="sidebar">
          <div className="sidebar-logo">
            <div className="logo-icon">
              <Cpu size={22} />
            </div>
            <div className="logo-text">
              <h1>RecEngine</h1>
              <span>SVD + NLP Pipeline</span>
            </div>
          </div>

          <div className="nav-section-label">Navigation</div>

          <NavLink
            to="/"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            end
          >
            <LayoutDashboard size={18} />
            <span>Dashboard</span>
          </NavLink>

          <NavLink
            to="/recommendations"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Sparkles size={18} />
            <span>Recommendations</span>
          </NavLink>

          <NavLink
            to="/nlp"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Wand2 size={18} />
            <span>NLP Extractor</span>
          </NavLink>

          <NavLink
            to="/explorer"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Search size={18} />
            <span>Item Explorer</span>
          </NavLink>

          <div className="nav-section-label">Models</div>

          <div className="nav-link" style={{ cursor: 'default', opacity: 0.6 }}>
            <BarChart3 size={18} />
            <span>SVD (From Scratch)</span>
          </div>
          <div className="nav-link" style={{ cursor: 'default', opacity: 0.6 }}>
            <BarChart3 size={18} />
            <span>Hybrid (SVD + NLP)</span>
          </div>
        </nav>

        {/* Main Content */}
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/recommendations" element={<Recommendations />} />
            <Route path="/nlp" element={<NLPExplorer />} />
            <Route path="/explorer" element={<Explorer />} />
          </Routes>
        </main>
      </div>
    </>
  );
}

export default App;


