# DESIGN.md --- IndoFundamental

> Product and visual design source of truth. This document defines the
> user experience and design system. It is not a screenshot prompt and
> it is not permission to invent product scope.

## 1. Product definition

**IndoFundamental is a conversational AI equity-research workstation for
Indonesian listed companies.**

A user asks a natural-language research question. The system
investigates structured financial data and narrative disclosures, runs
deterministic calculations, tests competing explanations, and returns a
long-form report with traceable evidence.

It must feel like a serious research tool that happens to use
conversation---not a chatbot wrapped around PDFs, a stock-market
dashboard, or a generic SaaS admin template.

### Product promise

> Ask a difficult question about an Indonesian company or group of
> companies. Receive a reasoned, source-traceable investigation---not a
> shallow list of ratios.

### Capabilities

-   Explain financial statements and notes to accounts (CALK).
-   Analyze profitability, growth, liquidity, leverage, cash conversion,
    earnings quality, capital allocation and balance-sheet risk.
-   Compare two or more issuers using aligned periods and comparable
    definitions.
-   Apply sector-specific frameworks rather than one universal ratio
    checklist.
-   Investigate accounting policies, management discussion,
    related-party transactions, contingencies, commitments, segments and
    other material disclosures.
-   Calculate valuation using methods appropriate to the issuer and
    sector.
-   Build bull/base/bear scenarios, sensitivities and stress tests.
-   Separate business quality from valuation attractiveness at a
    timestamped market price.
-   Produce an investment thesis, counter-thesis, risk register and
    conditional decision.
-   Teach users to read and analyze real statements with worked examples
    based on retrieved source documents.
-   Support screening and issuer discovery through conversation instead
    of a separate dashboard.

The system must say when the available corpus cannot support a
conclusion. Financial statements without current market-price data
cannot establish whether a stock is cheap or expensive today.

## 2. UX concept: one research conversation, not a multi-tab application

### Core interaction

The primary interface is one continuous, vertically scrollable
conversation:

1.  User asks a question in plain language.
2.  The assistant briefly indicates what it is doing (identify issuers,
    retrieve filings, calculate metrics, check evidence).
3.  The answer streams into the conversation.
4.  The result becomes a structured long-form research report made of
    narrative and relevant exhibits.
5.  Clicking a citation opens the exact supporting document/page/table.
6.  The user asks a follow-up in the same conversation; relevant
    research context and evidence remain available.

**A report is a rich assistant message in the conversation, not a
separate one-page destination.** It can be very long. Do not cap it to a
fixed-height card, force pagination, or compress it into one viewport.
Use natural document flow, clear section hierarchy, and optional
in-report navigation only when report length justifies it.

### Information architecture

Keep the initial application deliberately small: - **New research** ---
starts a conversation. - **Conversation history** --- searchable/recent
research sessions. - **Settings** --- provider/model status, data
sources, appearance and local configuration as appropriate.

Do not create primary navigation tabs for Companies, Compare, Screener,
Learning, Reports, Portfolio, Dashboard or Analytics. These are
capabilities or conversation intents, not separate destinations in the
initial product.

Examples: - "Bandingkan BBCA, BBRI, dan BMRI" invokes multi-company
research. - "Cari emiten dengan arus kas operasi yang konsisten" invokes
screening. - "Ajarkan saya membaca CALK persediaan" invokes learning. -
"Buat valuasi sensitivitas BBCA" invokes valuation. - "Simpan laporan
ini" saves the report/conversation through an explicit action.

Avoid a row of permanent mode tabs. The system should infer the task. If
explicit control is useful, expose a small optional control inside the
composer (for example, Auto / Deep research), not a second navigation
system.

### Desktop layout

``` text
┌──────────────────┬──────────────────────────────────────────────────────┐
│ Minimal sidebar  │ Conversation header                                 │
│                  ├──────────────────────────────────────────────────────┤
│ New research     │                                                      │
│ Search history   │ User question                                        │
│ Recent sessions  │                                                      │
│                  │ Assistant research status (quiet, compact)           │
│                  │                                                      │
│                  │ Long-form research report                            │
│                  │  - thesis and executive summary                      │
│                  │  - narrative analysis                                │
│                  │  - inline tables / charts / formulas                 │
│                  │  - risks / counter-thesis / conclusion                │
│                  │  - citations                                         │
│                  │                                                      │
│ Settings         │ Sticky composer at bottom                            │
└──────────────────┴──────────────────────────────────────────────────────┘

Evidence drawer appears only after a citation is opened.
```

-   Sidebar: approximately 216--232 px on wide desktop; collapsible on
    smaller screens.
-   Main reading column: target 760--900 px, with comfortable text
    measure of roughly 65--85 characters.
-   Evidence drawer: contextual, approximately 340--400 px on wide
    screens; hidden by default.
-   Composer: sticky at the bottom of the conversation, aligned to the
    report column.
-   The report scrolls naturally. Do not put the report in a second
    nested scroll container.
-   Keep the conversation header quiet. No ticker tape, KPI strip or
    permanent dashboard toolbar.

### Mobile and narrow screens

-   Collapse the sidebar into a navigation drawer.
-   Keep the report in one readable column.
-   Open evidence in a bottom sheet or full-screen source view.
-   Tables may scroll horizontally only when necessary; keep labels and
    units legible.
-   Charts must resize without clipping.
-   The composer must not cover the last report paragraph or citation.

## 3. Research report: narrative first, exhibits second

The report should read like a well-edited equity research note while
allowing follow-up investigation through chat.

### Possible report sections

The model selects sections based on the question and available evidence.
Do not force every section into every answer.

1.  **Executive conclusion** --- direct answer, decision stance and the
    most important qualification.
2.  **Investment thesis** --- why the business may create or destroy
    value.
3.  **What changed** --- revenue, margins, costs, capital, cash flow,
    credit quality or other drivers.
4.  **Financial statement analysis** --- interpretation of income
    statement, balance sheet and cash flow statement.
5.  **Earnings quality and accounting review** --- cash conversion,
    accruals, estimates, policies, unusual items and disclosures.
6.  **Sector-specific analysis** --- only metrics and operating drivers
    relevant to that issuer.
7.  **Valuation** --- method selection, assumptions, inputs, scenario
    range and sensitivity.
8.  **Risks and counter-thesis** --- strongest opposing evidence and
    what would invalidate the thesis.
9.  **Investment conclusion** --- separate company quality from price
    attractiveness; state what is known, unknown and conditional.
10. **Sources and methodology** --- exact sources, periods, formulas,
    assumptions and data limitations.

### Reasoning quality contract

A strong report must: - Answer the actual decision, not merely restate
the question. - Explain causal drivers, not just list ratios. - Connect
numbers to relevant narrative disclosures. - Compare like with like:
period basis, consolidation scope, currency, accounting basis and metric
definition. - Explain why a metric matters for this sector and where it
can mislead. - Distinguish reported facts from calculated metrics,
estimates and assumptions. - Test at least one plausible
counter-explanation for material conclusions. - Explain missing evidence
and uncertainty. - Cite material factual claims close to the claim. -
State the as-of date for market data and distinguish it from
financial-statement periods.

Do not expose hidden chain-of-thought. Present concise, inspectable
reasoning: evidence, calculation, interpretation, assumption,
counterargument and conclusion.

Depth should be proportional to the question. A definition can be short;
a multi-company investment decision should be comprehensive; a learning
request should teach progressively and use the actual source document
when available.

## 4. Finance-native visual language

The product should look like financial research software, not a generic
AI app.

Use finance-native information cues: - Issuer ticker and legal company
name. - Reporting period and period-end date. - Audited / unaudited /
limited-review status. - Consolidated / separate financial-statement
scope. - Currency, scale and units (Rp, Rp million, Rp billion, shares,
%, x). - Market-data as-of timestamp, exchange and price source. -
Fiscal-period labels and comparative columns. - Formula and denominator
definitions. - Page, note, table, sheet/cell and XBRL concept
references. - Explicit labels for reported, calculated, estimated and
scenario values. - Source-quality/review status when it changes
interpretation.

Use red and green only when they carry financial meaning. Never imply
green means "buy" or red means "sell" without a defined analytical
basis.

### Financial tables

-   Right-align numeric columns and use tabular numerals.
-   Left-align labels and explanations.
-   Show units and period labels in the header or immediately above.
-   Use consistent decimal precision within a table.
-   Use subtle row separators, restrained emphasis and no rainbow column
    backgrounds.
-   Distinguish reported values from derived metrics.
-   Show formulas or a calculation inspector for derived metrics.
-   Support notes and source references without cluttering every cell.

### Charts and analytical exhibits

Charts are optional and must earn their place in the argument.

Use them when they clarify multi-period trends, peer comparisons,
profit/cash-flow bridges, valuation sensitivity, bull/base/bear
scenarios, or segment/risk composition.

Do not insert a chart merely to make a report look visual. Never chart
missing or invented values. Avoid 3D charts, decorative gauges, fake
live tickers and gratuitous donut charts. Do not mix quarterly and
annual observations without explanation. Use a small table when it is
more precise.

Every chart needs a clear title, unit, period, labels, source/as-of
information and readable legend where needed. Provide accessible
text/table equivalents.

## 5. Evidence and source inspection

Citations are a defining product feature.

-   Place compact citation markers beside material claims, calculations
    and table rows where practical.
-   Clicking a citation opens a contextual evidence drawer or source
    sheet.
-   Show document title, issuer, period, source/publication information,
    review status, page/table locator and a short exact excerpt.
-   For PDFs, open the relevant page; for XLSX, show sheet and
    cell/table range; for XBRL, show concept, context, unit, dimensions
    and source document.
-   Allow the user to open the original document when available.
-   Keep the evidence drawer closed by default.
-   Never invent a source, page number, excerpt, URL or citation ID.
-   If a claim has no evidence, label it as an inference or remove it.

## 6. Visual direction

### Committed direction

**Design character:** precision research desk.

**Five adjectives:** analytical, restrained, credible, legible,
deliberate.

**Three-word essence:** evidence before conviction.

This is not a retro trading terminal, a newspaper clone or a generic
SaaS dashboard. It is a modern research workspace whose identity comes
from disciplined typography, financial data treatment, source
traceability and a calm reading experience.

### Signature design move

**Evidence-linked financial figures.**

Material figures and claims have a compact, consistent way to reveal
their source, formula or calculation lineage. The user can move from an
argument to exact supporting evidence without leaving the report. This
is functional product identity, not decoration.

### Palette --- starting tokens

Use a cool neutral paper-and-ink foundation with one restrained
blue-teal accent. Do not use purple gradients, warm beige/terracotta by
reflex, neon colors or many competing accents.

  Token                   Starting value   Use
  ----------------------- ---------------- ----------------------------------
  `--if-canvas`           `#F4F6F7`        App background
  `--if-surface`          `#FFFFFF`        Reading surface
  `--if-surface-subtle`   `#EDF1F3`        Quiet secondary surfaces
  `--if-text`             `#172631`        Main text
  `--if-text-muted`       `#667580`        Secondary text
  `--if-border`           `#D9E1E5`        Dividers and boundaries
  `--if-accent`           `#245B73`        Primary actions and active links
  `--if-accent-soft`      `#E8F0F3`        Subtle selected/hover states
  `--if-positive`         `#28724F`        Positive financial movement
  `--if-negative`         `#A94E4A`        Negative financial movement
  `--if-warning`          `#946A27`        Caution / provisional status

These are starting values, not permission to scatter hex codes through
components. Define semantic CSS variables and validate contrast. If the
live repository already has a coherent accessible system, inspect it and
document intentional refinements rather than replacing it blindly.

### Typography

-   Primary UI and report body: **Instrument Sans**, or a similarly
    distinctive and legible sans-serif if unavailable or unsuitable.
-   Financial figures and compact technical values: **IBM Plex Mono**,
    with tabular numerals enabled.
-   Use a restrained scale. Report titles should be clear, not oversized
    marketing headlines.
-   Use sentence case. Avoid all-caps eyebrow labels above every
    heading.
-   Do not default to Inter, Roboto or Arial as the primary brand face.
-   Load fonts locally or through a controlled dependency when possible;
    provide robust fallbacks.

### Spacing, geometry and surfaces

-   Use a 4 px base spacing scale; larger section spacing follows
    content hierarchy, not uniform padding everywhere.
-   Prefer 6--10 px radii for controls and small surfaces. Large report
    sections do not need rounded-card containers.
-   Use one border treatment for structure. Use elevation/shadow only
    for overlays that need layering.
-   Do not wrap every paragraph, metric, table and section in a card.
-   Use whitespace, alignment and typography to establish hierarchy.
-   Keep icons monochrome and consistent. Icons must communicate an
    action or object, not decorate empty space.
-   Avoid decorative background grids, glow, glassmorphism, gradients,
    floating orbs and stock illustrations.

### Color discipline

The interface is mostly neutral. Accent color identifies interaction and
focus. Semantic green/red is reserved for financial meaning. Do not
color every section, badge, chart series or button independently.

## 7. Components and interaction states

### Composer

-   Support multi-line research questions.
-   Provide clear send and keyboard behavior.
-   Offer source attachment/context only if implemented end-to-end.
-   Auto intent is the default; no permanent mode tabs.
-   Show a concise active research mode only when it changes the work.
-   Allow safe cancellation and communicate whether a task is still
    running.

### Research progress

Use compact, truthful status updates such as: - Identifying issuers and
reporting periods. - Retrieving financial facts and disclosures. -
Calculating and reconciling metrics. - Checking evidence and
counterarguments. - Preparing the research report.

Do not show fake percentage progress. A step is complete only when the
backend reports it.

### Streaming and long reports

-   Stream narrative progressively without layout jumps.
-   Preserve natural document flow.
-   Do not collapse long reports by default.
-   Add in-report section navigation only when length justifies it.
-   Keep the composer reachable without obscuring content.
-   Preserve scroll position when new content arrives unless the user is
    already at the bottom.

### Required component states

Every interactive component needs default, hover, active, keyboard
focus-visible, disabled, loading/streaming, empty, error and recovery
states.

Application states to design: - Empty conversation. - Research in
progress. - Partial report. - Completed report. - Evidence drawer
open/closed. - No evidence found. - Dataset incomplete/provisional. -
Market data unavailable/stale. - Model quota reached and fallback
selected. - All model providers unavailable. - Calculation failed or
input data inconsistent. - Document unreadable / OCR required. -
Save/export failure.

Errors explain what failed, what data is affected and the next safe
action. Never silently replace missing data with placeholders.

## 8. Report rendering contract

Render a validated, typed report representation---not arbitrary HTML or
executable code generated by the LLM.

Suggested block types: - `heading` - `paragraph` - `bullet_list` -
`numbered_list` - `citation` - `financial_table` - `chart` - `formula` -
`valuation_sensitivity` - `scenario_table` - `risk_register` -
`evidence_quote` - `callout` - `methodology_note`

Each data-bearing block has stable IDs and provenance references. Charts
refer to validated data series, not unverified values embedded in
arbitrary model prose. Unknown block types degrade safely to text and
are logged.

The exact schema belongs in versioned backend/API contracts. The
renderer supports narrative and exhibits in one continuous report.

## 9. Accessibility, responsiveness and performance

-   Target WCAG 2.2 AA.
-   All actions work by keyboard; focus indicators remain visible.
-   Do not communicate status by color alone.
-   Respect `prefers-reduced-motion`.
-   Use semantic headings, tables, buttons, labels and dialogs.
-   Maintain readable contrast and financial text sizes.
-   Support desktop, laptop and mobile.
-   Virtualize only when needed; do not break text selection, browser
    find, citations or reading flow.
-   Lazy-load document previews and large charts.
-   Keep the conversation shell responsive while reports and sources
    load.

## 10. Anti-AI-slop rejection checklist

Reject the implementation if it has these patterns without a clear
user-serving reason: - Dashboard full of identical KPI cards. - Many
top-level tabs for capabilities that belong in conversation. - Permanent
evidence panel that squeezes the report. - Purple/indigo gradients,
gradient text or glowing buttons. - Cream-and-terracotta editorial
styling by reflex. - Near-black plus neon accent by reflex. - Unmodified
shadcn/Tailwind starter styling presented as finished design. -
Inter/Roboto/Arial as an unconsidered primary typeface. - Repeated
all-caps micro-labels, meaningless 01/02/03 numbering or decorative
arrows. - Too many colors, badges, pills, icons or rounded containers. -
Chart in every section, decorative gauges, fake live tickers or invented
data. - Generic marketing copy such as "Unlock the power of AI". -
Placeholder text that survives into the product. - Animations on every
card or paragraph. - Report compressed into one screen or one
fixed-height card. - Polished static mockup whose controls do not work.

A distinctive interface is not achieved by adding visual effects. It
comes from deliberate, product-specific choices executed consistently.

## 11. Design review process

Before implementation: 1. Inspect the actual repository and existing UI.
2. Compare 2--3 relevant research/conversational product references.
Borrow interaction principles, not layouts or branding. 3. Confirm the
design direction against this document. 4. Define semantic tokens before
styling components. 5. Implement one representative end-to-end research
conversation before expanding the component set.

After implementation: 1. Run the application and inspect rendered
screens, not only source. 2. Review wide desktop, laptop and mobile. 3.
Inspect empty, streaming, completed, error and evidence states. 4. Test
a genuinely long report with a table, chart and citations. 5. Check
keyboard navigation, focus, contrast and reduced motion. 6. Compare the
result against this checklist and remove one unnecessary visual element
in the final polish pass. 7. Record what was actually tested and what
remains unverified.

Do not call a UI production-ready because the build succeeds.

## 12. Skills and design references

These are process/review references, not visual templates to copy.
Inspect current instructions and verify licenses/compatibility before
use.

### Recommended skill sources

-   **Anthropic `frontend-design`** --- brief-specific visual direction
    and design critique:
    `https://github.com/anthropics/skills/tree/main/skills/frontend-design`
-   **Vercel `web-design-guidelines`** --- accessibility, interaction,
    performance and interface review:
    `https://github.com/vercel-labs/agent-skills/tree/main/skills/web-design-guidelines`
-   **Samber `frontend-design-deslop`** --- optional anti-generic design
    critique and design-token discipline:
    `https://github.com/samber/cc-skills/tree/main/skills/frontend-design-deslop`
-   **Skills directory:** `https://www.skills.sh/topic/design`
-   **Vercel Agent Skills documentation:**
    `https://vercel.com/docs/agent-resources/skills`

Example project-local skill installation commands. Inspect source and
compatibility first; these are agent skills, not runtime application
dependencies.

``` bash
npx skills add anthropics/skills --skill frontend-design
npx skills add https://github.com/vercel-labs/agent-skills --skill web-design-guidelines
npx skills add https://github.com/samber/cc-skills --skill frontend-design-deslop
```

Use at most one primary design-generation skill and one review skill in
a given pass. Do not blindly merge contradictory rules. This product
brief takes precedence: calm, finance-native, conversational,
evidence-led and restrained.

### Engineering and agent workflow references

-   OpenAI Codex project instructions (`AGENTS.md`):
    `https://learn.chatgpt.com/docs/agent-configuration/agents-md`
-   OpenAI Cookbook --- iterative Codex development, bounded phases,
    acceptance criteria and evidence logs:
    `https://github.com/openai/openai-cookbook/blob/main/examples/codex/iterating-development-workflows-with-codex.md`
-   Vercel Web Interface Guidelines:
    `https://github.com/vercel-labs/web-interface-guidelines`

## 13. Design decision log

  -----------------------------------------------------------------------
  Decision                            Current position
  ----------------------------------- -----------------------------------
  Product shape                       One conversational research
                                      workspace

  Report behavior                     Long, scrollable, progressive, not
                                      paginated by default

  Navigation                          Minimal sidebar/history; no feature
                                      tabs

  Evidence                            Contextual drawer opened from
                                      citations

  Visual direction                    Precision research desk

  Signature move                      Evidence-linked financial figures

  Palette                             Cool neutral + restrained
                                      blue-teal; semantic financial
                                      colors only

  Typography                          Instrument Sans + IBM Plex Mono
                                      starting pair

  Charts                              Inline, optional, evidence-backed

  Theme                               Light-first; dark mode after light
                                      system is coherent

  LLM                                 Provider-neutral; Gemini during
                                      development, local Qwen later

  Data                                DuckDB for structured facts; Qdrant
                                      planned for vectors; originals on
                                      disk
  -----------------------------------------------------------------------

Change these decisions only when justified by user evidence, usability
testing, technical constraints or a documented trade-off---not agent
preference.
