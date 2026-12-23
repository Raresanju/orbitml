import { lazy, StrictMode, Suspense, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, NavLink, Route, Routes } from 'react-router';
import About from './pages/About';
import Breakup from './pages/Breakup';
import ConjunctionDetail from './pages/ConjunctionDetail';
import Conjunctions from './pages/Conjunctions';
import Findings from './pages/Findings';

const Live = lazy(() => import('./pages/Live'));
import Model from './pages/Model';
import Overview from './pages/Overview';
import Scenarios from './pages/Scenarios';
import './styles.css';

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return <span className="clock">{now.toISOString().slice(11, 19)} UTC</span>;
}

function App() {
  return (
    <BrowserRouter>
      <div className="shell">
        <header className="topbar">
          <NavLink to="/" className="brand" aria-label="orbitml home">
            <span className="brand-mark">ORBITML</span>
            <span className="brand-sub">conjunction risk</span>
          </NavLink>
          <nav className="nav" aria-label="Main">
            <NavLink to="/" end>Live</NavLink>
            <NavLink to="/overview">Overview</NavLink>
            <NavLink to="/findings">Findings</NavLink>
            <NavLink to="/conjunctions">Conjunctions</NavLink>
            <NavLink to="/scenarios">Scenarios</NavLink>
            <NavLink to="/breakup">Breakup</NavLink>
            <NavLink to="/model">Model</NavLink>
            <NavLink to="/about">How it works</NavLink>
          </nav>
          <div className="topbar-right">
            <Clock />
          </div>
        </header>
        <main className="main">
          <Routes>
            <Route
              path="/"
              element={
                <Suspense fallback={<div className="live-loading">Loading the 3-D view…</div>}>
                  <Live />
                </Suspense>
              }
            />
            <Route path="/overview" element={<Overview />} />
            <Route path="/conjunctions" element={<Conjunctions />} />
            <Route path="/conjunctions/:id" element={<ConjunctionDetail />} />
            <Route path="/findings" element={<Findings />} />
            <Route path="/scenarios" element={<Scenarios />} />
            <Route path="/breakup" element={<Breakup />} />
            <Route path="/model" element={<Model />} />
            <Route path="/about" element={<About />} />
            <Route path="*" element={<div className="page empty">Page not found.</div>} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
