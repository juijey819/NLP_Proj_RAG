import React from "react";
import katex from "katex";

function looksLikeLatexMath(raw: string): boolean {
  const s = raw.trim();
  if (!s) return false;
  if (/[\\^_{}=]/.test(s)) return true;
  // Avoid treating currency spans like "$100 atau $200" as math.
  if (/^\d[\d.,\s]*$/.test(s)) return false;
  return /[+\-*/()]/.test(s) && /\d/.test(s) && !/^\d[\d.,]*\s+[a-zA-Z]{3,}/.test(s);
}

function renderKatexHtml(expr: string, displayMode: boolean): string {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: "ignore",
      trust: false,
      maxExpand: 100,
      maxSize: 10,
    });
  } catch {
    return "";
  }
}

function renderPlainSegment(text: string, keyPrefix: string): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let idx = 0;
  while ((m = pattern.exec(text)) !== null) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**") && tok.endsWith("**")) {
      out.push(<strong key={`${keyPrefix}-b-${idx++}`}>{tok.slice(2, -2)}</strong>);
    } else if (tok.startsWith("*") && tok.endsWith("*") && !tok.slice(1, -1).startsWith(" ")) {
      out.push(<em key={`${keyPrefix}-i-${idx++}`}>{tok.slice(1, -1)}</em>);
    } else {
      out.push(tok);
    }
    last = pattern.lastIndex;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  // Order: inline code -> display $$...$$ / \[...\] -> inline \(...\) -> inline $...$
  const tokenRe = /(`[^`\n]+`|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^\n$]+?\$)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let keyIdx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(...renderPlainSegment(text.slice(lastIndex, match.index), `p-${keyIdx++}`));
    }
    const raw = match[0];
    if (raw.startsWith("`") && raw.endsWith("`")) {
      nodes.push(<code key={`c-${keyIdx++}`}>{raw.slice(1, -1)}</code>);
    } else if (
      (raw.startsWith("$$") && raw.endsWith("$$")) ||
      (raw.startsWith("\\[") && raw.endsWith("\\]"))
    ) {
      const expr = raw.slice(2, -2);
      const html = renderKatexHtml(expr, true);
      if (html) {
        nodes.push(
          <span
            key={`mdisp-${keyIdx++}`}
            className="md-math-block"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } else {
        nodes.push(raw);
      }
    } else if (raw.startsWith("\\(") && raw.endsWith("\\)")) {
      const html = renderKatexHtml(raw.slice(2, -2), false);
      if (html) {
        nodes.push(
          <span
            key={`minl-${keyIdx++}`}
            className="md-math-inline"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } else {
        nodes.push(raw);
      }
    } else if (raw.startsWith("$") && raw.endsWith("$")) {
      const inner = raw.slice(1, -1);
      if (looksLikeLatexMath(inner)) {
        const html = renderKatexHtml(inner, false);
        if (html) {
          nodes.push(
            <span
              key={`minl-${keyIdx++}`}
              className="md-math-inline"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        } else {
          nodes.push(raw);
        }
      } else {
        nodes.push(...renderPlainSegment(raw, `lit-${keyIdx++}`));
      }
    }
    lastIndex = tokenRe.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(...renderPlainSegment(text.slice(lastIndex), `tail-${keyIdx++}`));
  }
  return nodes;
}

const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{2,}:?\s*\|)+(?:\s*:?-{2,}:?\s*)?\|?\s*$/;
const ORDERED_ITEM_RE = /^(\d+)\.\s+(.*)$/;
const UNORDERED_ITEM_RE = /^[-*+]\s+(.*)$/;
const HR_RE = /^\s*(?:[-*_]){3,}\s*$/;

function normalizeSmashedTables(markdown: string): string[] {
  const rawLines = markdown.replace(/\r\n/g, "\n").split("\n");
  const out: string[] = [];
  let inFence = false;

  for (const line of rawLines) {
    if (line.trim().startsWith("```")) {
      inFence = !inFence;
      out.push(line);
      continue;
    }
    if (!inFence && line.includes("|") && /\|\s*:?-{2,}:?\s*\|/.test(line) && /\|\s+\|/.test(line)) {
      const parts = line.split(/\|\s+\|/).map((seg, idx, arr) => {
        let s = seg.trim();
        if (idx > 0 && !s.startsWith("|")) s = `| ${s}`;
        if (idx < arr.length - 1 && !s.endsWith("|")) s = `${s} |`;
        return s;
      });
      out.push(...parts);
      continue;
    }
    out.push(line);
  }
  return out;
}

function splitTableCells(rowLine: string): string[] {
  let trimmed = rowLine.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((c) => c.trim());
}

function parseAlignments(sepLine: string): Array<"left" | "center" | "right"> {
  return splitTableCells(sepLine).map((cell) => {
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    return "left";
  });
}

interface ListItemNode {
  lead: string;
  extras: Array<{ kind: "p"; text: string } | { kind: "ul"; items: string[] }>;
}

type ParsedBlock =
  | { kind: "h3" | "h4"; text: string }
  | { kind: "hr" }
  | { kind: "code"; lang: string; code: string }
  | { kind: "math"; expr: string }
  | { kind: "table"; headers: string[]; aligns: Array<"left" | "center" | "right">; rows: string[][] }
  | { kind: "ul"; items: ListItemNode[] }
  | { kind: "ol"; start: number; items: ListItemNode[] }
  | { kind: "p"; text: string };

function isStructuralStart(line: string, nextLine: string | undefined): boolean {
  const t = line.trim();
  if (!t) return false;
  if (
    t.startsWith("```") ||
    t.startsWith("#") ||
    HR_RE.test(t) ||
    ORDERED_ITEM_RE.test(t) ||
    UNORDERED_ITEM_RE.test(t) ||
    t.startsWith("$$") ||
    t.startsWith("\\[")
  ) {
    return true;
  }
  if (t.includes("|") && nextLine && TABLE_SEP_RE.test(nextLine.trim())) {
    return true;
  }
  return false;
}

function parseBlocks(markdown: string): ParsedBlock[] {
  const lines = normalizeSmashedTables(markdown);
  const blocks: ParsedBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push({ kind: "code", lang, code: codeLines.join("\n") });
      continue;
    }

    if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
      const closeTok = trimmed.startsWith("$$") ? "$$" : "\\]";
      if (trimmed.length > 2 && trimmed.endsWith(closeTok)) {
        blocks.push({ kind: "math", expr: trimmed.slice(2, -2) });
        i += 1;
        continue;
      }
      const mathLines = [trimmed.slice(2)];
      i += 1;
      while (i < lines.length) {
        const cur = lines[i].trim();
        if (cur.endsWith(closeTok)) {
          mathLines.push(cur.slice(0, -2));
          i += 1;
          break;
        }
        mathLines.push(lines[i]);
        i += 1;
      }
      blocks.push({ kind: "math", expr: mathLines.join("\n") });
      continue;
    }

    if (HR_RE.test(trimmed)) {
      blocks.push({ kind: "hr" });
      i += 1;
      continue;
    }

    if (trimmed.startsWith("### ") || trimmed.startsWith("#### ")) {
      blocks.push({ kind: "h4", text: trimmed.replace(/^#+\s+/, "") });
      i += 1;
      continue;
    }
    if (trimmed.startsWith("## ") || trimmed.startsWith("# ")) {
      blocks.push({ kind: "h3", text: trimmed.replace(/^#+\s+/, "") });
      i += 1;
      continue;
    }

    // Markdown Table
    if (trimmed.includes("|") && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1].trim())) {
      const headers = splitTableCells(trimmed);
      const aligns = parseAlignments(lines[i + 1].trim());
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length) {
        const rowT = lines[i].trim();
        if (!rowT || !rowT.includes("|") || HR_RE.test(rowT)) break;
        const cells = splitTableCells(rowT);
        while (cells.length < headers.length) cells.push("");
        rows.push(cells.slice(0, headers.length));
        i += 1;
      }
      blocks.push({ kind: "table", headers, aligns, rows });
      continue;
    }

    // Ordered List (preserves explicit numbering & absorbs continuation paragraphs/sub-bullets)
    const ordMatch = ORDERED_ITEM_RE.exec(trimmed);
    if (ordMatch) {
      const startNum = Math.max(1, parseInt(ordMatch[1], 10) || 1);
      const items: ListItemNode[] = [];

      while (i < lines.length) {
        const curTrim = lines[i].trim();
        const om = ORDERED_ITEM_RE.exec(curTrim);
        if (!om) break;
        const item: ListItemNode = { lead: om[2], extras: [] };
        i += 1;

        while (i < lines.length) {
          const look = lines[i];
          const lookT = look.trim();
          if (!lookT) {
            // Peek past blank lines: keep item open only if indented/sub-bullet OR next item is consecutive ordered
            let j = i;
            while (j < lines.length && !lines[j].trim()) j += 1;
            if (j >= lines.length) {
              i = j;
              break;
            }
            const afterBlank = lines[j].trim();
            if (ORDERED_ITEM_RE.test(afterBlank)) {
              i = j;
              break;
            }
            if (/^\s{2,}/.test(lines[j]) && UNORDERED_ITEM_RE.test(afterBlank)) {
              i = j;
              continue;
            }
            break;
          }
          if (ORDERED_ITEM_RE.test(lookT)) break;
          if (
            lookT.startsWith("#") ||
            lookT.startsWith("```") ||
            HR_RE.test(lookT) ||
            (lookT.includes("|") && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1].trim()))
          ) {
            break;
          }
          const subUl = UNORDERED_ITEM_RE.exec(lookT);
          if (subUl) {
            const subItems: string[] = [];
            while (i < lines.length && UNORDERED_ITEM_RE.test(lines[i].trim())) {
              subItems.push(UNORDERED_ITEM_RE.exec(lines[i].trim())![1]);
              i += 1;
            }
            item.extras.push({ kind: "ul", items: subItems });
            continue;
          }
          const paraLines: string[] = [lookT];
          i += 1;
          while (
            i < lines.length &&
            lines[i].trim() !== "" &&
            !isStructuralStart(lines[i], lines[i + 1])
          ) {
            paraLines.push(lines[i].trim());
            i += 1;
          }
          item.extras.push({ kind: "p", text: paraLines.join(" ") });
        }
        items.push(item);
      }
      blocks.push({ kind: "ol", start: startNum, items });
      continue;
    }

    // Unordered List
    if (UNORDERED_ITEM_RE.test(trimmed)) {
      const items: ListItemNode[] = [];
      while (i < lines.length) {
        const curT = lines[i].trim();
        const um = UNORDERED_ITEM_RE.exec(curT);
        if (!um) break;
        const item: ListItemNode = { lead: um[1], extras: [] };
        i += 1;
        while (i < lines.length) {
          const lookT = lines[i].trim();
          if (!lookT) {
            let j = i;
            while (j < lines.length && !lines[j].trim()) j += 1;
            if (j < lines.length && UNORDERED_ITEM_RE.test(lines[j].trim())) {
              i = j;
            }
            break;
          }
          if (isStructuralStart(lines[i], lines[i + 1])) break;
          item.extras.push({ kind: "p", text: lookT });
          i += 1;
        }
        items.push(item);
      }
      blocks.push({ kind: "ul", items });
      continue;
    }

    const paraLines: string[] = [trimmed];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !isStructuralStart(lines[i], lines[i + 1])
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    blocks.push({ kind: "p", text: paraLines.join(" ") });
  }

  return blocks;
}

function renderListItem(item: ListItemNode, key: number) {
  return (
    <li key={key}>
      <div>{renderInline(item.lead)}</div>
      {item.extras.map((ex, eIdx) =>
        ex.kind === "p" ? (
          <p key={eIdx} className="msg-li-subp">
            {renderInline(ex.text)}
          </p>
        ) : (
          <ul key={eIdx} className="msg-sub-ul">
            {ex.items.map((sub, sIdx) => (
              <li key={sIdx}>{renderInline(sub)}</li>
            ))}
          </ul>
        )
      )}
    </li>
  );
}

export function MarkdownProse({ content }: { content: string }) {
  const blocks = parseBlocks(content);
  return (
    <div className="msg-prose">
      {blocks.map((blk, idx) => {
        if (blk.kind === "h3") {
          return <h3 key={idx}>{renderInline(blk.text)}</h3>;
        }
        if (blk.kind === "h4") {
          return <h4 key={idx}>{renderInline(blk.text)}</h4>;
        }
        if (blk.kind === "hr") {
          return <hr key={idx} className="md-hr" />;
        }
        if (blk.kind === "code") {
          return (
            <pre key={idx} className="md-code-block">
              <code>{blk.code}</code>
            </pre>
          );
        }
        if (blk.kind === "math") {
          const html = renderKatexHtml(blk.expr, true);
          return html ? (
            <div
              key={idx}
              className="md-math-block"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          ) : (
            <p key={idx}>{blk.expr}</p>
          );
        }
        if (blk.kind === "table") {
          return (
            <div key={idx} className="md-table-wrap">
              <table className="md-table">
                <thead>
                  <tr>
                    {blk.headers.map((h, cIdx) => (
                      <th
                        key={cIdx}
                        style={{ textAlign: blk.aligns[cIdx] ?? "left" }}
                      >
                        {renderInline(h)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {blk.rows.map((row, rIdx) => (
                    <tr key={rIdx}>
                      {row.map((cell, cIdx) => (
                        <td
                          key={cIdx}
                          style={{ textAlign: blk.aligns[cIdx] ?? "left" }}
                        >
                          {renderInline(cell)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        if (blk.kind === "ul") {
          return (
            <ul key={idx}>
              {blk.items.map((item, j) => renderListItem(item, j))}
            </ul>
          );
        }
        if (blk.kind === "ol") {
          return (
            <ol key={idx} start={blk.start} className="msg-ol">
              {blk.items.map((item, j) => renderListItem(item, j))}
            </ol>
          );
        }
        return <p key={idx}>{renderInline(blk.text)}</p>;
      })}
    </div>
  );
}
