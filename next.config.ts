import type { NextConfig } from 'next';

// Static export: the whole site is served by Cloudflare Workers (static assets), with no Node server.
const nextConfig: NextConfig = {
  output: 'export',
  images: { unoptimized: true },
  reactStrictMode: true,
  trailingSlash: false,
};

export default nextConfig;
