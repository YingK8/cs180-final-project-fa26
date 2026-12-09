"""tablefill: scan a table, type a theme, fill the free space.

  tablefill demo   [--theme T]           a made-up cluttered table (no phone needed)
  tablefill fill   PATH [--theme T]      a frame saved from the live page (.npz), or a Stray Scanner recording
                                         (its folder or .zip; --frame N picks the frame, else the best one is chosen)
  tablefill live   test | usb | ADDRESS  the live page at http://localhost:8765
  tablefill themes                       the saved themes

Pictures go to outputs/ (the camera picture with the new objects, and the table from above). The new objects are
drawn as 3D models when assets/meshes holds Kevin's model library (meshes.zip and library.json); --boxes draws boxes.
"""
import argparse
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def run_fill(frame, args, stem):
    from . import draw, fill, model, render, scan, theme
    started = time.monotonic()
    loaded = model.load()
    library = render.library_if_drawable(not args.boxes)
    chosen = theme.resolve(args.theme, loaded.class_names)
    table = scan.scan_table(frame)
    result = fill.fill(table, loaded, chosen, seed=args.seed, strength=args.strength, max_objects=args.max_objects, library=library)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overlay_path, top_path = out / f'{stem}_camera.png', out / f'{stem}_above.png'
    render.picture(frame, table, result, library).save(overlay_path)
    draw.top_view(table, result).save(top_path)
    if args.animate and library is not None and len(result.boxes):
        pictures = render.growing_pictures(frame, table, result, library, 1280)
        video_path, gif_path = out / f'{stem}_growing.mp4', out / f'{stem}_growing.gif'
        seconds = render.write_growing_video(frame, table, result, library, video_path, pictures=pictures)
        render.write_growing_gif(frame, table, result, library, gif_path, pictures=render.resized_pictures(pictures, 960),
                                 prompt=args.theme.strip() or None)
        print(f'Wrote {video_path} and {gif_path} ({seconds:.0f} s)')
    print(f'Table {table.size[0]:.2f} x {table.size[1]:.2f} m with {len(table.real_objects)} objects already on it.')
    print(f'Theme {args.theme!r}: {chosen.origin}, table type {chosen.table_type}.')
    print(f'Added {len(result.names)} objects ({sum(s >= 0 for s in result.supports)} stacked) in {time.monotonic() - started:.1f} s: '
          + ', '.join(draw.label(n) for n in result.names))
    for note in result.notes:
        print('  note:', note)
    print(f'Wrote {overlay_path} and {top_path}')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='tablefill', description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('demo', 'fill'):
        command = commands.add_parser(name)
        if name == 'fill':
            command.add_argument('frame', help='a .npz frame saved from the live page, or a Stray Scanner recording (folder or .zip)')
            command.add_argument('--frame', dest='frame_index', type=int, help='Stray Scanner only: which frame (default: the best one)')
            command.add_argument('--save-frame', action='store_true', help='Stray Scanner only: also save the frame used to captures/')
        command.add_argument('--theme', default='', help='for example "kitchen items"; empty for no theme')
        command.add_argument('--seed', type=int, default=0)
        command.add_argument('--strength', type=float, default=2.0, help='how strongly the theme tilts the choice (0 = not at all)')
        command.add_argument('--max-objects', type=int, default=25)
        command.add_argument('--boxes', action='store_true', help='draw coloured boxes, not the 3D models')
        command.add_argument('--animate', action='store_true', help='also write an MP4 and a GIF of the objects appearing one by one')
        command.add_argument('--out', default=str(PROJECT / 'outputs'))
    live = commands.add_parser('live')
    live.add_argument('source', help='test, usb, or the Wi-Fi address Record3D shows')
    live.add_argument('--port', type=int, default=8765)
    commands.add_parser('themes')
    args = parser.parse_args(argv)
    try:
        run(args)
    except LookupError as problem:      # an unknown theme with no way to ask Claude, or Claude Code could not answer
        raise SystemExit(str(problem).strip("'\""))


def run(args):
    if args.command == 'demo':
        from . import synthetic
        frame, _ = synthetic.make_frame()
        run_fill(frame, args, f'demo_{slug(args.theme)}_{args.seed}')
    elif args.command == 'fill':
        from . import stray
        from .scan import Frame
        if stray.is_recording(args.frame):
            frame, index = stray.load_frame(args.frame, args.frame_index)
            stem = f'{Path(args.frame).stem}_f{index}'
            print(f'Stray Scanner recording {args.frame}: frame {index}' + (' (chosen)' if args.frame_index is None else ''))
            if args.save_frame:
                (PROJECT / 'captures').mkdir(exist_ok=True)
                frame.save(PROJECT / 'captures' / f'{stem}.npz')
                print(f'Saved captures/{stem}.npz')
        elif Path(args.frame).suffix == '.npz' and Path(args.frame).is_file():
            frame, stem = Frame.load(args.frame), Path(args.frame).stem
        else:
            raise SystemExit(f'{args.frame} is neither a .npz frame nor a Stray Scanner recording (a folder with rgb.mp4, or its .zip)')
        run_fill(frame, args, f'{stem}_{slug(args.theme)}_{args.seed}')
    elif args.command == 'live':
        from . import live
        live.serve(args.source, args.port)
    else:
        from . import theme
        for name, entry in sorted(theme.saved_themes().items()):
            print(f'{name:20s} {entry.get("table_type", "unknown"):16s} {len(entry.get("scores", {}))} types ({entry.get("origin", "")})')


def slug(text):
    return '_'.join(text.lower().split()) or 'none'


if __name__ == '__main__':
    sys.exit(main())
