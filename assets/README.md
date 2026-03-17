# Client Asset Overrides

The visual client in `src/play.py` supports optional PNG sprite overrides.
If a file is present in `assets/sprites/`, it will be loaded and used.
If it is missing, the client falls back to built-in procedural visuals.

## Card Icons

- `card_<card_id>.png`
- `<card_id>.png`
- `card_default.png`

Examples:
- `card_stone_warrior.png`
- `card_flame_sprite.png`

## World Sprites

Structures:
- `base_0.png`, `base_1.png`, `base.png`
- `tower_0.png`, `tower_1.png`, `tower.png`

Units and buildings:
- `unit_<template_id>.png`
- `building_<template_id>.png`
- `entity_<template_id>.png`
- `unit_default.png`, `building_default.png`, `entity_default.png`

## Tips

- Use transparent PNG with alpha.
- Keep sprites roughly square.
- Suggested source size: 128x128 or 256x256.
- Client scales images at runtime based on unit/building size.
