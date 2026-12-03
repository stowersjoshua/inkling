from gi.repository import Adw, Gtk

from . import APP_ID, VERSION, WEBSITE


def about() -> Adw.AboutDialog:
    d = Adw.AboutDialog(
        application_name="Inkling", application_icon=APP_ID, version=VERSION, developer_name="Joshua Stowers",
        copyright="© 2026 Joshua Stowers", license_type=Gtk.License.MIT_X11, website=WEBSITE, issue_url=f"{WEBSITE}/issues",
        comments="Turns photos into bold ink portraits, right on your computer.\n\n"
                 "Inspired by the work of the Japanese artist KYNE. Inkling is a fan project: it isn't affiliated "
                 "with or endorsed by the artist.")
    d.add_legal_section("Clothing model", "© NVIDIA Corporation", Gtk.License.CUSTOM,
                        "Inkling finds clothes with a SegFormer model, which NVIDIA licenses for "
                        "non-commercial research and evaluation only.")
    return d
