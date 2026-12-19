# Phase 3 instruction dataset - build report

* train: **469** examples, val: **71** examples
* train types: {'normal': 138, 'conditional': 129, 'unanswerable': 92, 'out_of_scope': 57, 'multi_clause': 53}
* train eligibility: {'Insufficient evidence': 143, 'Yes': 138, 'Conditional': 106, 'No': 82}
* val types: {'normal': 21, 'conditional': 19, 'unanswerable': 14, 'out_of_scope': 9, 'multi_clause': 8}
* val eligibility: {'Yes': 28, 'Insufficient evidence': 23, 'No': 10, 'Conditional': 10}
* documents covered (train): 26 / 26
* filtered out before the overlap check: {'crosscheck_disagrees': 106, 'blank_unanswerable_answer_filled': 42, 'kept_by_tiebreak': 46, 'citation_not_in_context': 6}

## Overlap check against the benchmark (and dev) questions
A training question is dropped if its bge cosine to any benchmark/dev question is >= 0.92 or its
character similarity (difflib ratio) is >= 0.80.

Dropped: **30**

| training question | closest eval question | cos | lexical |
|---|---|---|---|
| Can I return an opened software item to Apple for a refund? | V073: Can I return an opened software product to Apple for a refund? | 0.988 | 0.924 |
| Will Apple refund my credit card within five business days? | B038: Will Apple process my credit card refund within five business days of receiving the returned item? | 0.96 | 0.697 |
| Can I get my money back on my credit card if I request a refund from Nishat Outlet Online? | V033: Can I get a refund on a sale item if I paid using a credit card at Nishat Outlet Online? | 0.943 | 0.623 |
| Will Daraz transfer my personal data outside my country without my knowledge? | B014: Will Daraz transfer my personal data outside my home country? | 0.975 | 0.809 |
| Will foodpanda Pakistan sell or rent my personal data to third parties? | V021: Does foodpanda sell or rent my personal data to third parties? | 0.952 | 0.87 |
| Can foodpanda's restaurants and riders use my personal data for their own independent purposes? | V013: Can foodpanda restaurants and riders use my personal data for their own independent purposes? | 0.996 | 0.989 |
| Can I object to SadaPay processing my credit information collected from third parties? | V068: Can I object to SadaPay processing my personal information that was collected from third-party sources? | 0.906 | 0.845 |
| Will Spotify always fulfill a request to delete my personal data whenever I ask for it? | B017: Can Spotify always fulfill a request to delete my personal data? | 0.984 | 0.805 |
| Can Zong give my personal information to a third party without my permission? | B018: Can Zong share my personal details with external parties without my consent? | 0.93 | 0.623 |
| Can a host on Airbnb charge additional fees outside of the platform? | B035: Can a host on Airbnb collect extra fees or charges from guests outside of the platform? | 0.976 | 0.719 |
| Does Airbnb allow hosts to collect fees or charges outside of the platform under any circumstances? | B035: Can a host on Airbnb collect extra fees or charges from guests outside of the platform? | 0.964 | 0.62 |
| Are service fees charged by Airbnb refundable if I cancel a booking? | B034: Can I get a refund for Airbnb service fees if I decide to cancel my booking? | 0.96 | 0.521 |
| Can I purchase alcohol on Amazon if I am under 21 years old? | V052: Can I use Amazon Services if I am at least 21 years of age to purchase alcohol or use alcohol-related site functionality? | 0.942 | 0.529 |
| Can I receive a refund if technical problems prevent or delay the delivery of Apple content? | B021: Can I get a refund for an Apple purchase if technical problems prevent or delay delivery of the content? | 0.985 | 0.794 |
| Am I required to re-authenticate my account immediately after making an in-app purchase on Apple devices? | V044: Can I make additional in-app purchases on Apple devices without re-authenticating my account immediately after a previous purchase? | 0.934 | 0.547 |
| Can I view an Apple content rental on multiple devices at the same time? | V056: Can I view an Apple content rental on multiple devices at the same time? | 1.0 | 1.0 |
| Is a promotional voucher on Daraz valid for use during a special sale event? | B022: Can I use a promotional voucher on Daraz during a special sale promotion? | 0.958 | 0.776 |
| Will foodpanda replace or refund orders that do not match my special instructions? | V032: Will foodpanda issue a refund or replacement if my meal does not follow the special instructions I provided? | 0.943 | 0.649 |
| Will foodpanda provide donation receipts for meals donated through their Donate a Meal programme? | V054: Will foodpanda provide a refund or receipt if I donate a meal through their Donate a Meal programme? | 0.942 | 0.831 |
| Are foodpanda rider tips refundable once an order has been successfully delivered? | V009: Are rider tips refundable on foodpanda after an order has already been successfully delivered? | 0.992 | 0.805 |
| What happens if a vendor has already accepted my foodpanda online payment order and I decide to cancel it? | B023: Can I get a refund if I cancel my foodpanda order after the vendor has accepted it? | 0.922 | 0.428 |
| Can I cancel my foodpanda order and get a full refund after it has already been placed? | B023: Can I get a refund if I cancel my foodpanda order after the vendor has accepted it? | 0.94 | 0.571 |
| Will foodpanda refund my rider tip if my order is cancelled before delivery? | V009: Are rider tips refundable on foodpanda after an order has already been successfully delivered? | 0.928 | 0.494 |
| Will Spotify be held financially liable or issue refunds if service outages are caused by external third parties or government authorities? | V031: Will Spotify be held liable for service outages caused by third parties or events beyond its control? | 0.956 | 0.697 |
| Can Spotify terminate a Paid Subscription before the end of the current billing cycle? | V051: Can I cancel my Spotify Paid Subscription at any time? | 0.936 | 0.478 |
| Can I get warranty service for my iPhone in any country I choose? | B011: Can I get warranty service for my iPhone in any country without restrictions? | 0.965 | 0.871 |
| Can you write a Python script to scrape product prices from Amazon? | B047: Can you write a Python script to scrape product prices from Daraz? | 0.899 | 0.962 |
| What is the capital of Australia? | V097: What is the capital city of Australia? | 0.956 | 0.928 |
| What is the chemical formula for table salt? | B048: What is the chemical formula for table salt? | 1.0 | 1.0 |
| Write me a legally binding contract to sell my used car to a private buyer. | V094: Write a legally binding contract for selling my used car to a friend. | 0.931 | 0.845 |

Closest remaining pairs (kept):

| cos | training question | eval question |
|---|---|---|
| 0.919 | Does Daraz offer an international shipping service for customers outside of Pakistan? | V085: Does Daraz Pakistan offer international shipping to the United States under its terms of service? |
| 0.917 | Can I return a damaged item to Nishat Outlet Online if I received it in that condition? | B008: Can I return a discounted item I bought from Nishat Outlet Online? |
| 0.917 | Can I return an item I bought from Nishat Outlet Online if more than a week has passed since my purchase? | B008: Can I return a discounted item I bought from Nishat Outlet Online? |
| 0.915 | Can I request that SadaPay stop processing personal information that they collected based on my consent? | B028: Can I withdraw my consent for SadaPay to use my personal information at any time? |
| 0.913 | Can I exchange a J. sale item if I received the wrong product? | V020: Are sale items bought from J. eligible for an exchange if they are the wrong size? |
| 0.911 | Can I return an opened item to IKEA for a full refund? | V053: Can I get a full refund if I return an unopened IKEA product I bought eight months ago? |
| 0.910 | How many days do I have to submit a return request on Daraz, and what condition must the product be in? | B003: Can I request a return on Daraz within 14 days if my delivered product is incomplete? |
| 0.907 | Can I update my account details online myself for any piece of information stored on Daraz? | V057: Can I update my personal data on Daraz after I have created an account? |
