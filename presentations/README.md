# Final project presentation (editable)

## File

- **`FCE_Final_Project_Deck.pptx`** — native PowerPoint (editable text, shapes, colors).  
  Open in **PowerPoint**, **LibreOffice Impress**, or **Google Slides** (File → Import).

## Regenerate from source

```bash
pip install -r presentations/requirements-deck.txt
python scripts/build_pitch_deck.py
```

## After generation: what to customize

1. **Slide 1 & 13** — Replace `[Your name]`, `[Course]`, `[Date]`, email.
2. **Slides 7 & 11** — Replace dashed gray **screenshot placeholders** with real app captures (Insert → Pictures, or delete placeholder and paste). Suggested crops are labeled on-slide.
3. **Speaker notes** — Each slide has **Notes** (View → Notes in PowerPoint) with concise talk-track hints.
4. **Theme** — To match your university template: **Design → Slide Master** and set fonts/colors once; child slides inherit if you apply a theme on top (you may need to re-apply title styles).

## Slide map (13 slides)

| # | Focus |
|---|--------|
| 1 | Title + hero accents |
| 2 | Problem |
| 3 | Solution pipeline |
| 4 | System overview |
| 5 | In-app workflow (Photo → … → Coach) |
| 6 | Methods & stack |
| 7 | UI placeholders (4 panels) |
| 8 | Use-case cards |
| 9 | Challenges & improvements |
| 10 | Live demo checklist |
| 11 | Outcome / hero screenshot |
| 12 | Conclusion |
| 13 | Thank you / Q&A |

## Design intent

- Minimal **ink / muted / teal** palette aligned with the Streamlit product.
- **No embedded chart images** — only native shapes and text for easy edits.
- **No fake metrics** — demo and screenshots carry proof.
