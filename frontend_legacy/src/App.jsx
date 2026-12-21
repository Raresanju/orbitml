import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import OrbitML from './pages/OrbitML';

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<OrbitML />} />
      </Routes>
    </Router>
  );
}

export default App;
