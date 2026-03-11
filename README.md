curl -X POST "https://--z-image-turbo-.modal.run" \
  -H "Content-Type: application/json" \
  -H "Modal-Key: wk-K" \
  -H "Modal-Secret: ws-x" \
  -d '{
    "prompt": "Amateur candid iPhone selfie of a 24 year-old Muslim woman wearing a modest hijab, soft natural makeup, calm and slightly confused facial expression, brows subtly furrowed. High angle view, medium shot, visible grain and digital artifacts, close-up portrait. Wearing a long-sleeve loose white blouse with black polka dots and a flowing skirt. No revealing clothing. The hijab is neatly wrapped, neutral beige color. The setting is a casually decorated room featuring a desk with a round mirror and a few decorative items. Warm natural lighting, slightly grainy, authentic candid feeling, unpolished realism, holding gold iPhone Pro Max, messy room background, soft shadows, natural skin texture, realistic proportions, modest fashion aesthetic",
    "width": 1024,
    "height": 1024,
    "steps": 9,
    "seed": 535345345,
    "loras": [
      { "id_or_url": "zit-v5.safetensors", "weight": 0.7 }
    ]
  }'