import { STUB_BANNER_TEXT } from '../utils/verdict';
import { FlaskIcon } from './Icons';

export function StubNotice() {
  return (
    <div className="stub-strip" role="note">
      <FlaskIcon />
      <span>{STUB_BANNER_TEXT}</span>
    </div>
  );
}
