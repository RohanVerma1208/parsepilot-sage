// src/lib/http.jsx
import axios from "axios";

const api = axios.create({
  // If you use Vite proxy, keep "/api"; otherwise use your full backend URL.
  baseURL: "http://127.0.0.1:8000/api/" ,
  timeout: 1800000,
});

api.interceptors.request.use((config) => {
  // Use the SAME key your auth flow stores (you used "access_token" above)
  const token = localStorage.getItem("access_token");
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (r) => r,
  (error) => {
    const msg =
      error?.response?.data?.detail ||
      error?.response?.data?.message ||
      error?.message ||
      "Request failed";
    error._friendly = msg;
    return Promise.reject(error);
  }
);

export default api;
