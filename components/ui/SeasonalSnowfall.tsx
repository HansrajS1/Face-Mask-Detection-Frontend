
"use client";

import Snowfall from "react-snowfall";

export default function SeasonalSnowfall() {
  const month = new Date().getMonth();

  const isWinterSeason =
    month === 10 || month === 11 || month === 0;

  if (!isWinterSeason) return null;

  return (
    <Snowfall
      color="#ffffff"
      snowflakeCount={
        typeof window !== "undefined" && window.innerWidth < 768
          ? 40
          : 100
      }
      speed={[0.5, 1.5]}
      radius={[0.5, 3]}
      wind={[-0.5, 1]}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 9999,
        pointerEvents: "none",
      }}
    />
  );
}
 