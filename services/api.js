const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, '')

async function request(path, options = {}) {
  let response

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers: {
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...options.headers,
      },
    })
  } catch {
    throw new Error(`Could not connect to the API at ${API_BASE_URL}. Check that your FastAPI server is running and VITE_API_BASE_URL is correct.`)
  }

  if (!response.ok) {
    const details = await response.text()
    throw new Error(details || `API request failed (${response.status} ${response.statusText}).`)
  }

  if (response.status === 204) return null

  const contentType = response.headers.get('content-type') || ''
  if (!contentType.includes('application/json')) {
    throw new Error(`Expected a JSON response from ${path}.`)
  }

  return response.json()
}

export function predictPhonePrice(phone) {
  return request('/predict', {
    method: 'POST',
    body: JSON.stringify(phone),
  })
}

export function compareAlgorithms() {
  return request('/compare')
}

export function fetchAnalytics() {
  return request('/analytics')
}

export function fetchPredictionHistory() {
  return request('/history')
}
