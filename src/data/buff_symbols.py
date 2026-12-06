"""White glyph masks from the attribute legend, packed as 16-bit rows."""

SYMBOL_ROWS = {
    "hp": "0000 0000 0c18 3f7c 21c6 6082 6002 6e06 3ffe 1ffc 1ff8 0ff0 03e0 0180 0000 0000",
    "defense": "0000 0180 07e0 0e70 1db8 17c8 0ff0 1ff8 1ff8 1ff8 1ff8 0ff0 0fe0 03c0 0000 0000",
    "break_power": "0080 0080 0080 0080 07f0 01c0 01c0 01ce 01cc 31c8 31c0 39c0 1dc0 0dc0 0280 0000",
    "critical_damage": "0000 0000 0c00 0e00 0f0c 0fbc 0ff8 0ff8 3ff8 fcde 3c3e 1c3c 0010 0000 0000 0000",
    "incoming_healing": "0610 0e18 1f38 1f3c 3f9c 3f9e 7fce 7fcf fee7 fe67 fe67 fce6 7de6 7fc0 3f80 0000",
    "attack": "0000 0004 00ce 0078 0070 01f8 01ec 03e0 07c0 0f00 1e00 3e00 3800 2000 0000 0000",
    "critical_rate": "0080 0080 0180 0380 0780 07f8 0ff0 1ff0 01e0 00e0 01c0 318c 791e 1918 0000 0000",
    "overlimit_strength": "0000 0000 3ffc 3ffe 3ffe 3f3e 3f1e 030e 0100 3c60 3e7e 3f7e 3ffe 3ffc 0000 0000",
    "healing": "0600 0600 0f00 0f00 1f80 3f80 3f80 7fb8 7fb8 7e38 7efe 7efe 7e38 7fb8 3fb8 0f00",
    "fire_damage": "0180 0180 03c0 03c0 07b0 1fb0 3f70 7ef8 7cfc 7dfc 79fe 71fe 703e 703c 383c 0c30",
    "earth_damage": "0100 0380 0380 07c0 07e0 0ee0 0e70 1c70 3d38 3bbc 73fc 77fc e000 ffff ffff 0000",
    "ice_damage": "03c0 03c0 03c8 fb9f f99f 7dbe 7e7e 0000 0ee0 7dfe 7dbe f99f f3df 03c0 03c0 03c0",
    "lightning_damage": "0070 00e0 03e0 07c0 0f80 1f80 3f3e 7e7c 7df8 01f0 03e0 07c0 0780 0e00 1c00 1000",
    "dark_damage": "0000 4106 c182 83c3 8ff3 c3c3 c183 c107 e107 f00f fc7b cff6 618e 381c 0ff0 0180",
    "wind_damage": "07fc 1fff 3ff8 3e1c 780e 7007 71c3 63e3 77f3 77f3 7ff3 3ff7 9ffe 6ffc 3ff8 1ff0",
    "wood_damage": "03c0 03e0 07e0 07e0 37e4 33e4 31ce 398e 3c9e 3c3e 3e3e 3e7e 1f7c 1f78 0f78 0760",
    "water_damage": "03c0 06e0 04e0 0cf0 08f0 18f8 10f8 10fc 31fc 31fc 337c 327c 1678 1e78 0f70 07e0",
    "light_damage": "0080 02a0 0eb8 198c 31c6 31c6 27f2 ffff 0ff8 73c7 71c6 398e 3ebc 1ebc 06f0 0080",
}
