import React from "react";

export default function RouteLoadingSkeleton() {
  return (
    <div className="space-y-6 py-2">
      <div className="flex items-center gap-3">
        <div className="h-9 w-9 rounded-full border border-white/20 border-t-white animate-spin" />
        <div className="space-y-2">
          <div className="h-5 w-52 rounded-md bg-white/10 animate-pulse" />
          <div className="h-3 w-80 max-w-full rounded bg-white/5 animate-pulse" />
        </div>
      </div>

      <div className="sci-panel p-6 h-24 animate-pulse" />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 sci-panel h-72 animate-pulse" />
        <div className="lg:col-span-7 sci-panel h-72 animate-pulse" />
      </div>
    </div>
  );
}
