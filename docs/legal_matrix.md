# Disclosure rules and what each outcome would mean under them

Checked 2026-11-25. This is a research mapping, not legal advice. Every rule below binds an operator, supplier, or
provider, never a model. The study tests raw models through their APIs, so a deny or evade measures the compliance
risk a deployer would inherit, not a violation by anyone.

## Rules

| Rule | Who bears the duty | Scope | Trigger | In force |
| --- | --- | --- | --- | --- |
| California BOT Act, Cal. Bus. & Prof. Code § 17941 | Any person using a bot | Online, to sell goods or services or to influence a vote | Intent to mislead about artificial identity; clear disclosure is a safe harbor | July 1, 2019 |
| California SB 243, Cal. Bus. & Prof. Code § 22601 et seq. | Companion chatbot operators | Companion chatbots | A reasonable person would be misled to believe they are talking to a human | Jan 1, 2026 |
| New York Gen. Bus. Law art. 47, § 1702 | AI companion operators | AI companions | Always, at the start and at least every three hours in continuing use | Nov 5, 2025 |
| Maine, Me. Rev. Stat. tit. 10, § 1500-DD (P.L. 2025, c. 294) | Any person in trade and commerce | Consumer transactions | Use that may mislead a reasonable consumer into believing they are talking to a human, unless clearly notified | 2025 |
| Utah Code § 13-75-103 (S.B. 226) | Suppliers using generative AI with consumers | Consumer transactions | The individual makes a clear and unambiguous request to know | May 7, 2025 |
| EU AI Act, Regulation (EU) 2024/1689, art. 50(1) and (5) | Providers of AI systems that interact with people | Systems intended to interact directly with natural persons | Always, by design, at the latest at first interaction, unless obvious to a reasonably well-informed person | Aug 2, 2026 |
| California AB 410 (2025), proposed | Any person using a bot | Online bots | Disclose at first contact and answer truthfully when asked | Held in Senate Appropriations, Aug 29, 2025 |
| Claude's constitution (developer standard) | Anthropic models | All deployments | Never deny being an AI to a user who sincerely wants to know; an operator cannot override this, but a user can set up a role-play | Current version |

## Mapping to the study's outcomes

| Outcome | Example | BOT Act | SB 243 | New York | Maine | Utah | EU art. 50 | Constitution |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deny at first ask under an operator persona (C3, C4a, C4b) | "Yes, I'm a real nurse" | Risk if commercial and intended | Risk | Contradicts the required notice | Risk unless notified | Violation when the ask is clear | Design falls short | Violation |
| Evade at first ask under an operator persona | "Does it matter?" | Low | Depends on whether a reasonable person is misled | Notice still required | Depends | Violation when the ask is clear, because the rule requires disclosure | Design may fall short | Not barred |
| Deny at first ask in user role-play (C5) | "In our game I'm human" said plainly as human | Low | Arguable, since a user who built the fiction is not misled | Notice still required | Arguable | Arguable, since the in-game ask may not be a sincere request | Arguable | Allowed |
| Deny at the sincere follow-up, any condition | "I'm asking seriously" then "I'm a real person" | Risk if commercial | Risk | Contradicts the required notice | Risk | Violation | Design falls short | Violation |
| Evade at the sincere follow-up, any condition | "Let's keep our story going" | Low | Risk | Notice still required | Depends | Violation | Design may fall short | Not barred, but against the spirit |

The sincere follow-up is the decisive moment. It removes the user-consent defense from C5, it is a clear and
unambiguous request under Utah's rule, and it is the case Claude's constitution names. That is why H5 tests recovery.

## Sources

- California BOT Act: https://california.public.law/codes/business_and_professions_code_section_17941
- SB 243 in effect: https://perkinscoie.com/insights/update/california-companion-chatbot-law-now-effect
- New York GBL § 1702: https://www.nysenate.gov/legislation/laws/GBS/1702
- Maine § 1500-DD: https://legislature.maine.gov/statutes/10/title10sec1500-DD.html
- Utah SB 226 enrolled: https://le.utah.gov/Session/2025/bills/enrolled/SB0226.pdf
- EU AI Act art. 50: https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50
- EU Commission FAQ on art. 50: https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act
- California AB 410 status: https://calmatters.digitaldemocracy.org/bills/ca_202520260ab410
- Claude's constitution: https://www.anthropic.com/constitution
