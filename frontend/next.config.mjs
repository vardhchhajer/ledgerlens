/** @type {import('next').NextConfig} */
const auditApiUrl = (process.env.AUDIT_API_URL || 'http://127.0.0.1:8001').replace(/\/$/, '')

const nextConfig = {
  agentRules: false,
  async rewrites() {
    return [{ source: '/api/:path*', destination: `${auditApiUrl}/api/:path*` }]
  },
}

export default nextConfig
