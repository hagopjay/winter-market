/** `url` as seen from the directory `base`, or from the page without one. The library names a
 *  directory with or without a slash at its end. */
export function resolveURL(url, base) {
  return new URL(url, base ? base.replace(/\/*$/, '/') : document.baseURI);
}
