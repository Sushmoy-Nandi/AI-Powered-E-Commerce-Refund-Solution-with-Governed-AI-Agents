# ReturnGuard Official E-Commerce Return & Refund Policy Manual (v2.4)

## Clause POL-101: Standard 30-Day Return Window
Customers may request a full refund for eligible merchandise within **30 calendar days** from the verified delivery timestamp (`order_delivered_customer_date`). Claims submitted after 30 calendar days are outside the standard return window and cannot be auto-approved unless covered by the Courier Delay Exception (Clause POL-102).

## Clause POL-102: Courier Late Delivery Grace Period
If an order experienced a carrier delivery delay exceeding 3 days past the original `order_estimated_delivery_date`, the return window is extended up to **45 calendar days** from delivery. Orders marked as delayed or damaged in transit qualify for priority evaluation.

## Clause POL-201: Non-Returnable & Hygiene-Restricted Categories
For health, safety, and hygiene compliance, items in the following product categories are strictly **non-returnable** for change-of-mind, sizing, or preference reasons:
- `health_beauty` (opened cosmetics, skincare, personal care)
- `underwear_beachwear` (intimate apparel and swimwear)
- `food_drink` (perishable food and beverages)
- `diapers_and_hygiene` (sanitary and hygiene products)
- `gift_cards_vouchers` (digital vouchers and prepaid codes)
Exception: If an item in a restricted category arrives physically defective or damaged (`defective_damaged`), is reported within 7 days of delivery, and passes photographic authenticity verification (`image_match_score >= 0.70`, `ai_generated_image_prob < 0.25`), it may be escalated to a human supervisor for exception approval.

## Clause POL-301: Original Tags, Packaging, and Wardrobing Prevention
All returned apparel, watches, accessories, electronics, and home goods must retain their **original manufacturer tags (`has_original_tags = True`)** and serial labels. Items showing signs of temporary wear ("wardrobing") or missing original tags are ineligible for autonomous refund disbursement and must be routed for manual review or denial.

## Clause POL-401: Photographic & AI-Forensics Evidence Verification
Claims citing `defective_damaged`, `wrong_item_sent`, or `missing_parts` require photographic evidence evaluated by the ReturnGuard Vision Module:
1. **CLIP Product-Image Alignment (`image_match_score`)**: Must be at least `0.55` confirming the uploaded photo matches the ordered product category and item description.
2. **Synthetic / AI-Generated Image Detection (`ai_generated_image_prob`)**: Must not exceed `0.40`. Any uploaded photo flagged for synthetic manipulation, metadata stripping, or generative inpainting is immediately blocked from auto-approval and escalated with a forensics alert.

## Clause POL-501: Autonomous Payout Cap & Risk Score Thresholds
Under ReturnGuard Governance Guardrails:
- **Autonomous Approval (`AUTO_APPROVED`)**: Permitted **only** when ALL of the following hold simultaneously:
  1. Claim complies with Return Window (`POL-101` / `POL-102`), Category Eligibility (`POL-201`), and Tag Requirements (`POL-301`).
  2. ML Behavioral Fraud Risk Score is strictly below **0.25** (`risk_score < 0.25`).
  3. Total refund amount is strictly below **\$50.00** (`item_price < 50.00`).
  4. Image forensics checks pass (`POL-401`).
- **Human-in-the-Loop Escalation (`ESCALATED_HITL`)**: Triggered whenever `item_price >= 50.00`, `0.25 <= risk_score < 0.65`, or a policy exception requires supervisor discretion.
- **Governed Denial Gate (`PENDING_DENY_CONFIRMATION`)**: In accordance with ReturnGuard safety rules, no autonomous agent may finalize a permanent denial without a Human-in-the-Loop checkpoint confirmation when disputed or borderline, and every decision is recorded in the SHA-256 hash-chained immutable audit log.
