<p align="center"><img src="docs/banner.png" alt="Inkling: turn photos into bold ink portraits"></p>

Inkling is a Linux app that turns your photos into flat, graphic portraits. Save them as wallpapers, print them, or stick them on the fridge.

It draws from your photo instead of generating a new picture, so the pose, hair and expression stay yours. Everything runs on your computer, and your photos never leave it.

![Four photos, each above the portrait Inkling made from it](docs/examples.webp)

## What you can do

- **Pick a look.** Choose from nine styles, then change the colors, line weight, amount of detail, clothes and backdrop.
- **Fix a face.** Click an eye, eyebrow, nose or mouth to move, resize or hide it. You can adjust the smile too.
- **Add or remove lines.** Click a line to remove it, or bring back one that was left out, such as a pair of glasses.
- **Paint over mistakes.** Tell Inkling what is hair, skin, clothes or background, and your brush follows the edges in the photo.
- **Draw your own lines** in ink or white.
- **Undo one spot** with the Restore brush, without losing the rest of your work.
- **Save or print.** Save as PNG, JPEG, SVG or PDF, sized for your screen, your phone or paper. Save a project to keep editing later.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshot-dark.webp">
  <img src="docs/screenshot.webp" alt="Inkling with a portrait open and its mouth selected">
</picture>

## Install

You need a 64-bit Linux desktop with GTK 4 and libadwaita 1.5 or newer.

```sh
git clone https://github.com/stowersjoshua/inkling.git
cd inkling
./install.sh
```

The installer doesn't need root. It downloads about 200 MB of models and adds Inkling to your app launcher. If something is missing, it tells you what to install.

To update, run `git pull` and then `./install.sh` again. To remove Inkling, run `./install.sh --remove`.

## Good to know

- Portraits and people work best. A clear face and good light help.
- White beards stay white, and glasses are left out until you bring them back with the Lines tool.
- In a side view, you can adjust the eyes and eyebrows, but not the nose or mouth.

## License

Inkling's code is under the [MIT license](LICENSE).

**One of the models it downloads is for non-commercial research and evaluation only.** Please read [MODELS.md](MODELS.md) before using Inkling for anything else.

## Credits

Inkling is inspired by the work of the Japanese artist **KYNE**. It's a fan project, and isn't affiliated with or endorsed by the artist. If you love the style, please support the original work.

The photos are in the public domain (CC0). The examples are by [Avel Chuklanov](https://commons.wikimedia.org/wiki/File:PNW_(Unsplash).jpg), [Brooke Cagle](https://commons.wikimedia.org/wiki/File:She%27s_Self-conscious_(Unsplash).jpg), [Martin Miranda](https://commons.wikimedia.org/wiki/File:Brunette_woman_near_brick_wall_(Unsplash).jpg) and [Allef Vinicius](https://commons.wikimedia.org/wiki/File:Dark-haired_woman_by_a_tree_(Unsplash).jpg), and the second one has a few touch-ups made in the app. The photo in the screenshots is by [Alex Lambley](https://commons.wikimedia.org/wiki/File:Daring_(Unsplash).jpg). The lettering is [Bricolage Grotesque](https://github.com/ateliertriay/bricolage).
