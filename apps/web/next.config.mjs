/** @type {import('next').NextConfig} */
const apiBase = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";

const nextConfig = {
  reactStrictMode: true,
  transpilePackages: ["@vortex/shared"],
  async rewrites() {
    return [
      {
        source: "/api-proxy/:path*",
        destination: `${apiBase}/:path*`,
      },
    ];
  },
};

export default nextConfig;
