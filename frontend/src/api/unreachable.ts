/** What every screen says when /api can't be reached. */
export const UNREACHABLE_MESSAGE = "Can't reach the server. Is the backend running?";

/** True for the error every screen shows when /api can't be reached. */
export function isUnreachable(error: Error | null | undefined): boolean {
  return error?.message === UNREACHABLE_MESSAGE;
}
