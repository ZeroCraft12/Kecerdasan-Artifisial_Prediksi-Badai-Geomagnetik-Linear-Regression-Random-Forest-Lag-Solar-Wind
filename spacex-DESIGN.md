---
version: alpha
name: Spacex
description: "SpaceX designs, manufactures and launches advanced rockets and spacecraft. The company was founded in 2002 to revolutionize space technology, with the ultimate goal of enabling people to live on other"
sourceUrl: "https://spacex.com"

colors:
  primary: "#0000ee"
  on-primary: "#ffffff"
  background: "#000000"
  text: "#f0f0fa"
  text-muted: "#0000ee"

typography:
  display:
    fontFamily: "D-DIN-Bold"
    fontSize: 80px
    fontWeight: 400
    lineHeight: 0.95
    letterSpacing: 1.6px
  heading:
    fontFamily: "D-DIN-Bold"
    fontSize: 60px
    fontWeight: 400
    lineHeight: 0.9
    letterSpacing: -1px
  body:
    fontFamily: "D-DIN, Arial, Verdana, sans-serif"
    fontSize: 13px
    fontWeight: 700
    lineHeight: 0.94
    letterSpacing: 1.17072px

spacing:
  base: 3px
  scale: [3, 6, 12, 15, 18, 24, 30, 60]

radius:
  sm: 4px
  md: 8px
  lg: 32px

motion:
  duration-fast: 200ms
  duration-base: 500ms
  duration-slow: 1000ms
  easing: "cubic-bezier(0.19, 1, 0.22, 1)"

breakpoints: [600px, 960px]
---

## Rationale

SpaceX's design system reflects a brand identity built on technological precision, ambition, and forward momentum. The measured tokens reveal a deliberately austere visual language: pure black backgrounds paired with high-contrast electric blue and near-white text create an environment that feels both futuristic and corporate, evoking spacecraft interiors and mission control rooms. This darkness serves dual purposes—it minimizes visual fatigue during long viewing sessions (common for users researching complex technical products) and provides dramatic contrast for imagery of rockets and space. The typography system, anchored in the geometric D-DIN typeface at large, confident scales (60–80px for headings), communicates authority and technical sophistication. Spacing that scales in narrow increments (3px base unit) allows for pixel-perfect precision in a system designed to feel engineered rather than organic, reinforcing the brand's focus on exacting engineering and measurable performance.

The motion system—with its distinctive easing curve and graduated durations—suggests purposeful, controlled animation rather than playful flourish. This reflects SpaceX's positioning as a serious, capability-driven organization where every visual element serves function. The measured breakpoints at 600px and 960px indicate a mobile-first responsive approach, necessary for reaching audiences across devices while maintaining the impact of hero imagery that defines spaceflight marketing.

## 1. Visual Theme & Atmosphere

The site operates in **dark mode exclusively**. Black (#000000) as the dominant background creates a void-like environment, deliberately evoking space itself. This choice is not decorative—it's thematic and functional. Against this void, electric blue (#0000ee) becomes a commanding accent, appearing in interactive elements, muted text, and emphasis points. The near-white text color (#f0f0fa) has a cool undertone, avoiding pure white's harshness and maintaining the technological aesthetic without sacrificing readability.

The overall atmosphere is **mission-critical**. There are no soft shadows, rounded forms are minimal (largest radius is 32px, used sparingly), and surfaces feel hard and engineered. This visual restraint signals that the product—rockets, spacecraft, internet service—is serious, tested, and performance-proven.

## 2. Color System

**Primary accent: Electric blue (#0000ee)**  
The blue is pure and intense, appearing in navigation, interactive states, and as a secondary text color. At full saturation, it commands attention without being warm or inviting; it's purely functional.

**Background: Pure black (#000000)**  
Provides maximum contrast and serves as a neutral canvas for high-impact imagery (hero shots of Starship, launches, Earth from space).

**Text hierarchy:**
- **Primary text:** #f0f0fa (near-white, cool tone)
- **Muted/secondary text:** #0000ee (blue reuse, creating a limited but intentional palette)

This two-color text strategy forces clear hierarchy—primary information is always light, secondary or interactive elements are blue. There is no middle gray; contrast is binary.

**Contrast ratio (primary text vs. background):**
#f0f0fa on #000000 achieves approximately **19:1 contrast**, well above WCAG AAA standards. Even blue text (#0000ee on #000000) hits roughly **3.5:1**, falling slightly below AA for body text but acceptable for larger headings and interactive elements given the site's technical context.

## 3. Typography

**Type family:** D-DIN (with Arial and Verdana as fallbacks)  
D-DIN is a geometric sans-serif with strong geometric forms—each letter reads as precisely engineered. The font choice communicates technical competence and modernity without being trendy.

**Display tier (80px, 0.95 line height):**  
Ultra-large, bold headings with extremely tight line spacing (0.95 = 76px gap between lines on 80px text). This compression creates a monolithic visual block, forcing users to absorb the message as a unified shape. Letterspacing of 1.6px adds breathing room within the tight verticals, preventing words from feeling cramped.

**Heading tier (60px, 0.9 line height):**  
Only slightly smaller, maintaining visual dominance. A tightened -1px letterspacing creates optical density—the negative spacing pulls characters together for a more engineered, intentional appearance.

**Body tier (13px, 700 weight, 1.17px letterspacing):**  
Interestingly, body text is **bold by default** (font-weight 700), which is unconventional. This suggests that even small text must convey authority and clarity. The 1.17px letterspacing is generous relative to the small size, preventing visual noise and maintaining the geometric aesthetic.

**Line heights across the system are consistently tight** (0.9–0.95 for display/heading), prioritizing visual density and monumentality over traditional reading comfort. This works because headings are brief and users scan rather than read long passages.

## 4. Components & Patterns

Given the absence of explicit CTAs, pricing, or authentication on the measured page, the component system appears to prioritize **hero sections, sectioned content blocks, and typography-driven navigation**. 

**Interactive elements** are likely anchored by blue (#0000ee) with the site's high contrast ensuring focus states are visually obvious. The easing curve (cubic-bezier(0.19, 1, 0.22, 1)) suggests that interactions **feel responsive and slightly elastic**—not instant, but animated with intention, arriving at their end state with a soft ease-out.

**Buttons and links** would inherit the blue primary color, appearing as either:
- Solid blue background with white text (high emphasis)
- Blue outline or text-only (secondary/tertiary)

**Cards or content blocks** likely have minimal decoration: perhaps a thin blue border (1–2px) or reliance on spacing and typography to create visual separation rather than background colors or shadows.

## 5. Spacing & Layout

**Base unit: 3px**  
The system scales in increments: 3, 6, 12, 15, 18, 24, 30, 60. This granular base allows for precise alignment and a sense of optical engineering. Multiples of 3 suggest a grid-based approach, possibly an 8-point system at larger scales but refined to 3px at smaller scales for typography and micro-spacing.

**Responsive breakpoints: 600px (mobile/tablet) and 960px (desktop)**  
The 600px breakpoint suggests this is a mobile-first system. At 600px, layouts shift from multi-column to single-column, ensuring hero imagery and headlines remain impactful on small screens. The 960px breakpoint unlocks desktop-scale layouts, likely enabling side-by-side content blocks and wider hero widths.

**Expected layout patterns:**
- Full-width hero sections with minimal padding (60px or 30px top/bottom)
- Sections separated by 60px vertical spacing (generous, creating breathing room)
- Content blocks using 24–30px internal padding
- Typography-driven layouts with text rarely exceeding ~600px width (optimized for reading long-form content about missions or specs)

## 6. Motion & Interaction

**Motion durations:**
- **Fast:** 200ms (micro-interactions: hover states, button feedback, small toggles)
- **Base:** 500ms (standard transitions: navigation slides, modal opens, section reveals)
- **Slow:** 1000ms (dramatic reveals: hero image fades, parallax effects, section animations)

**Easing: cubic-bezier(0.19, 1, 0.22, 1)**  
This curve is non-standard and worth unpacking. The control points (0.19, 1, 0.22, 1) create a motion path that starts slow, accelerates through the middle, and ends with a slight overshoot—a characteristic **ease-out-back** shape. Interactions feel controlled but energetic, never robotic. Combined with the slow 1000ms duration, this easing makes hero section reveals and large transitions feel cinematic and intentional.

**Interaction philosophy:**
- Hover states are likely color shifts (text or background to blue) with fast (200ms) feedback
- Navigation and modal transitions use the base 500ms duration for standard usability
- Hero image reveals, parallax scrolling, and section animations leverage the slow 1000ms with the distinctive easing for dramatic impact
- No bounce or elastic effects; the easing curve's overshoot is subtle, avoiding playfulness in favor of precision

## Accessibility

### Contrast Ratios

**Primary text (#f0f0fa) on background (#000000):**  
Contrast ratio ≈ **19:1** — **exceeds WCAG AAA** (7:1). Safe for all text sizes and weights.

**Muted/secondary text (#0000ee) on background (#000000):**  
Contrast ratio ≈ **3.5:1** — **below WCAG AA** (4.5:1 for normal text). This is a concern for body-length text in blue. However, if blue is reserved for interactive elements (links, buttons) or short labels, the visual context mitigates risk. Recommend: use blue sparingly for small text; reserve primary text color for body copy exceeding 12 words.

**Blue (#0000ee) on white or light backgrounds (if any exist in nested modals/overlays):**  
Would fail contrast. Ensure blue is never used as text on light backgrounds—always pair with dark backgrounds or invert to white text on blue.

### Minimum Requirements

- **Touch target minimum: 44×44px**  
  Interactive elements (buttons, links, navigation items) must occupy at least 44×44px of tap-able area. Given the large typography (13px body is bold), buttons inheriting this weight will naturally meet size requirements if padding follows the spacing scale (18px or 24px padding creates ~48–52px tall buttons).

- **Focus indicator: 2px outline, 2px offset**  
  All focusable elements require a visible focus state. Recommended: 2px solid blue (#0000ee) outline with 2px spacing from the element's edge. This maintains visual hierarchy while meeting WCAG 2.4.7 (Focus Visible).

- **Keyboard navigation:**  
  All interactive elements must be reachable via Tab, with logical tab order (left-to-right, top-to-bottom). Given the dark theme and high contrast, focus indicators will be highly visible.

- **Motion preferences:**  
  Respect `prefers-reduced-motion` media query. For users with motion sensitivity, reduce animation durations to 0ms (instant transitions) or 100ms (fast, imperceptible), and disable parallax or scroll-triggered animations.
