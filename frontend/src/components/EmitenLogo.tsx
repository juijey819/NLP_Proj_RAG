"use client";

import React, { useState } from "react";

export function EmitenLogo({
  ticker,
  logoPath,
  size = 28,
  label,
}: {
  ticker: string;
  logoPath?: string | null;
  size?: number;
  label?: string;
}) {
  const [failed, setFailed] = useState(false);
  const code = (ticker || "").trim().slice(0, 2).toUpperCase();
  const hasImage = Boolean(logoPath) && !failed;
  const innerSize = Math.max(16, size - 6);

  return (
    <span
      className={
        hasImage ? "emiten-logo emiten-logo-img-box" : "emiten-logo emiten-logo-fallback"
      }
      style={{ width: size, height: size }}
      aria-hidden={hasImage ? undefined : true}
    >
      {hasImage ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={logoPath!}
          alt={label ? `Logo ${label}` : `Logo ${ticker}`}
          width={innerSize}
          height={innerSize}
          className="emiten-logo-img"
          onError={() => setFailed(true)}
        />
      ) : (
        code
      )}
    </span>
  );
}
