import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  // Let phones and tablets on the local network load the dev server
  // (e.g. http://192.168.1.2:3000). Without this, Next.js blocks its dev
  // scripts for any origin other than localhost and the page never starts.
  allowedDevOrigins: ["192.168.*.*", "10.*.*.*", "172.*.*.*", "*.local"],
  partialPrefetching: true,
};

export default nextConfig;
