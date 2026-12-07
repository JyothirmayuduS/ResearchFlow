import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Stage 1: keep classic SSR auth (Supabase cookies) without Cache Components constraints.
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
