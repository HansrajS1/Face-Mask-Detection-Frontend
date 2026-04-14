"use client";

import dynamic from "next/dynamic";

const ProMaskDetector = dynamic(
  () => import("./ProMaskDetector"),
  { ssr: false }
);

export default function ClientDetector() {
  return <ProMaskDetector />;
}