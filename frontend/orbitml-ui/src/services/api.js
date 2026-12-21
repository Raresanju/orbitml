// API service for communicating with the backend
const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

class ApiService {
  constructor() {
    this.baseUrl = API_BASE_URL;
  }

  async health() {
    const response = await fetch(`${this.baseUrl}/api/health`);
    return response.json();
  }

  async info() {
    const response = await fetch(`${this.baseUrl}/api/info`);
    return response.json();
  }

  async getOrbits(hours = 24, stepMinutes = 30) {
    const response = await fetch(
      `${this.baseUrl}/api/orbits?hours=${hours}&step_minutes=${stepMinutes}`
    );
    return response.json();
  }

  async predictLive(model = 'ensemble', hours = 24, stepMinutes = 30, topK = 50) {
    const response = await fetch(
      `${this.baseUrl}/api/predict?model=${model}&hours=${hours}&step_minutes=${stepMinutes}&top_k=${topK}`
    );
    return response.json();
  }

  async getISSOrbit(hours = 24, stepMinutes = 30) {
    const response = await fetch(
      `${this.baseUrl}/api/iss?hours=${hours}&step_minutes=${stepMinutes}`
    );
    return response.json();
  }

  async predict(satellites, model = 'ensemble') {
    const response = await fetch(`${this.baseUrl}/api/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        satellites,
        model,
      }),
    });
    return response.json();
  }
}

export const apiService = new ApiService();
