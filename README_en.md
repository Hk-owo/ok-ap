<div align="center">

  <img src="icons/icon.png" alt="ok-ap logo" width="160" />

  <h1>ok-ap</h1>

  <p>
    An open-source automation tool for <b>Azur Promilia</b>, built on <a href="https://ok-script.com/">ok-script</a>.
  </p>

  <p>
    <img src="https://img.shields.io/badge/platform-Windows-blue" alt="Platform" />
    <img src="https://img.shields.io/badge/license-AGPL--3.0-green" alt="License" />
  </p>

  <p>
    <b>English</b> | <a href="README.md">简体中文</a> | <a href="README_ja.md">日本語</a>
  </p>

  <p>
    <a href="https://longer-sausage.github.io/ok-ap/">Docs</a> |
    <a href="https://ok-ap-workshop.longersausage.com">Workshop</a> |
    <a href="https://github.com/longer-sausage/ok-ap/releases">Releases</a>
  </p>

  <p>
    Community:
    <a href="https://discord.gg/vVyCatEBgA">Discord</a> |
    <a href="https://qm.qq.com/q/Bhyd5wM69q">QQ Group 1121173471</a> |
    <a href="https://pd.qq.com/s/djmm6l44y">QQ Channel</a>
  </p>

</div>

## ✨ Highlights

- **Visual-only interaction**: Reads the screen and simulates normal keyboard
  and mouse input—no memory reading, file modification, or process injection.
- **Local & cloud play**: Supports Windows clients (CN / JP) and the Official
  Cloud Game, with minimized background runs and auto-reconnect on cloud.
- **Workshop & customization**: Install community routes, patrols, and combat
  plans by share code, or record your own routes and add custom extensions.
- **Quality of life**: Multi-account rotation, 5 UI languages, key remapping,
  live UID blur for OLED screens, and automatic UID masking in screenshots.

## 🎯 Features

### Dailies & Events

| Feature | Description |
| --- | --- |
| **Daily Routine** | Run dailies across multiple accounts and get a summary report. Optionally include Crisis Raid and Auto Gifting |
| **Daily Commissions** | Farm material, boss, equipment, and event stages using the highest affordable stamina multiplier |
| **Weekly Bosses** | Cycle through weekly bosses (往厄残影) in your chosen order. The queue saves your place after each reward claim |
| **Crisis Raid** | Farm the surprise stage first, then the permanent stage. Claim rewards at the highest multiplier your remaining keystones allow |
| **Improve Crisis Raid Grades** | Choose difficulties and a target grade. Run only stages below that grade without opening chests or spending keystones |
| **Auto Abyss** | Play this season’s stages (汐变圜影) in order. Skip three-star clears and stop if a run earns fewer than three stars |
| **Kibo Skill Survey** | Repeat the first room of 塑流 IV to use Kibo skills and claim compendium rewards (Simplified Chinese servers only, with the 16:9 keyboard and mouse layout) |
| **Auto Gifting** | Send gifts in list order, in batches up to each character’s limit. Only gifts marked with a heart are sent by default |
| **Daily Claims** | Collect mail, daily surprise boxes, daily/weekly activity, and pass rewards |
| **Shiny Treasures** | Auto-buy character growth items, Kibo growth items, and Rainbow Starlink Cards by default. Each has its own toggle. The Kibo tab scrolls down one screen automatically. Eggs and discounted gifts are optional |
| **Auto Pami Post Office** | Open unread letters in Pami Post Office and reply automatically |
| **Limited Events** | Automate supported events for full rewards (e.g., Minamoto Chiyo's Hunting Festival) |

### Homestead

| Feature | Description |
| --- | --- |
| **Home Daily** | Harvest crops, buy seeds, adjust farm huts, and fill orders. Optionally refresh normal orders when materials are missing |
| **Order Blacklist** | Find orders by name or required material and add them to the blacklist. Matching orders are automatically refreshed or skipped |
| **Home Terminal** | Scan inventory, queue item and gear crafting with star/quality rules, and auto-restock low items |
| **Wait for Crafting and Sales** | Set separate crafting and sales lists. The script returns home to collect finished items and sell them based on market prices |
| **Kibo Incubation** | Collect hatched Kibo and refill empty slots with new eggs |
| **Kibo Hut Manager** | Auto-lock by stats or name, filter-clean shiny/star-color Kibo, and batch evolve |

### Open World

| Feature | Description |
| --- | --- |
| **Map Patrol** | Plan cross-map flight patrols on full-color maps, log rare Kibo sightings, and export route reports |
| **Shiny Hunt Routes** | Clear enemies along recorded walking or flying routes. By default, spotting a shiny pauses the route and triggers an alert |
| **AI Agent Auto-Catch** | During Super Queue hunts and patrols, the AI uses consecutive frames to aim at special Kibo and the script throws cards automatically |
| **Gathering Routes** | Follow recorded routes to chop trees, mine ore, pick up items, and collect eggs |
| **Auto-Adjust World Level** | Set a target world level for routes and patrols. When a shiny appears, the script tries to switch to the highest level unlocked in the area |

### Combat & Assists

| Feature | Description |
| --- | --- |
| **Auto Combat** | Built-in combat logic for 20+ characters, team combos, party-based plan matching, dodging, parrying, and sound cue detection |
| **Character Recognition** | Bind multiple outfits to the same character for reliable matching across teams and languages |
| **Auto Minigames** | Take over Zuzanka's Ladder, Rhythm Game, Treasure Unlock, and Kibo Friends automatically |
| **Auto Gathering** | Auto-pickup, mine, and chop while exploring, with per-category toggles and blacklists |
| **Star Link Assist** | Auto-aim and click the target ring during Star Link bonding |
| **Skip Dialog & Auto Sprint** | Skip story dialogs and optional popups; hold Shift to sprint with automatic character swaps |

### Scheduling & Workshop

| Feature | Description |
| --- | --- |
| **Super Queue** | Combine patrols, routes, crafting orders, and dailies into looping or scheduled plans |
| **Workshop** | Synced with the [Workshop website](https://ok-ap-workshop.longersausage.com) to install, update, or share routes, patrols, and combat plans |

## 📥 Download & Docs

Available as a Windows installer or portable archive, with in-app updates:

- **Download**:
  [GitHub Releases](https://github.com/longer-sausage/ok-ap/releases)
- **Guides**:
  [Online Docs (Chinese)](https://longer-sausage.github.io/ok-ap/) |
  [Workshop Guide (Chinese)](docs/workshop.md) |
  [Cloud Guide (Chinese)](cloud/README.md) |
  [Developer Quickstart (Chinese)](docs/dev/quickstart.md)

## ⚠️ Disclaimer

- Free and open-source for personal learning and technical exchange only. It
  simulates ordinary UI input and never reads memory, modifies files, or
  injects into the game.
- Using automation tools carries the risk of warnings, reward deductions, or
  account bans. Use at your own risk; the project and contributors accept no
  liability.
- Commercial use, boosting services, and resale are strictly prohibited.

## 📄 License

Licensed under [AGPL-3.0](LICENSE).
